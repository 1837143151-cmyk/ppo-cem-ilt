"""Response dictionary and grid conversions for forward-only boundary search."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

GRID = 2
FIELD_SIGMAS = (0, 8, 24, 64, 16, 16, 10, 10, 10, 10, 16, 8)


def dct_fields(height, width, grid):
    ys, xs = (
        np.arange(height, dtype=np.float32) + 0.5,
        np.arange(width, dtype=np.float32) + 0.5,
    )
    fields, pairs, seen = [], [], {}
    for sigma in FIELD_SIGMAS:
        if sigma == 0:
            u = v = 0
        else:
            ordinal = seen.get(sigma, 0)
            seen[sigma] = ordinal + 1
            count = FIELD_SIGMAS.count(sigma)
            angle = np.pi / 4 if count == 1 else ordinal * (np.pi / 2) / (count - 1)
            u = int(round(height * grid * np.cos(angle) / (np.pi * sigma)))
            v = int(round(width * grid * np.sin(angle) / (np.pi * sigma)))
            assert u or v
        pairs.append([u, v])
        value = np.cos(np.pi * u * ys[:, None] / height) * np.cos(
            np.pi * v * xs[None, :] / width
        )
        fields.append(value.astype(np.float32))
    assert len({tuple(mode) for mode in pairs}) == len(FIELD_SIGMAS) == 12
    return fields, pairs


class Environment:
    def __init__(self, device, dct=False):
        from pylitho.exact import LithoSim

        self.device = device
        self.sim = LithoSim("./config/lithosimple.txt")
        self.dct = dct
        cv2.setNumThreads(1)

    @torch.no_grad()
    def measure(self, mask):
        from .optics import resize

        full = resize(mask, self.target.shape)
        assert not full.requires_grad
        nom, hi, lo = self.sim(full)
        self.forwards += 1
        binary = (nom >= 0.5).float()
        inside, outside = self.sites.values(nom)
        m = dict(
            l2=float((binary - self.target).square().sum()),
            epe=float((inside < 0.5).sum() + (outside >= 0.5).sum()),
            pvband=float(((hi >= 0.5) != (lo >= 0.5)).sum()),
            fp=float((binary * (1 - self.target)).sum()),
            fn=float(((1 - binary) * self.target).sum()),
        )
        return m, (nom, hi, lo)

    def reset(self, record):
        from .optics import OfficialSites

        self.record = record
        self.target = record["target"].float().to(self.device)
        self.mask = record["mask"][::GRID, ::GRID].float().to(self.device).clone()
        self.sites = OfficialSites(self.target)
        self.forwards = 0
        self.steps = 0
        self.accepted = 0
        self.base = record["metrics"].copy()
        self.current, self.outputs = self.measure(self.mask)
        assert self.current == self.base, (self.current, self.base)
        self.initial_mask = self.mask.clone()
        self.trace = []
        self.cached = None

    @torch.no_grad()
    def features(self):
        if self.cached is not None:
            return
        nom, hi, lo = self.outputs
        binary = (nom >= 0.5).float()

        def small(x):
            return F.avg_pool2d(x[None, None], GRID, GRID)[0, 0].cpu().numpy()

        mask_np = self.mask.cpu().numpy()
        target_np = small(self.target)
        soft = small(self.target - nom)
        miss = small(self.target * (1 - binary))
        extra = small((1 - self.target) * binary)
        inner, out = self.sites.values(nom)

        def scatter(points, vals):
            result = np.zeros_like(mask_np)
            xy = (points // GRID).cpu().numpy()
            np.add.at(result, (xy[:, 0], xy[:, 1]), vals.cpu().numpy())
            return result

        e_in = scatter(self.sites.inner, (inner < 0.5).float())
        e_out = scatter(self.sites.outer, (out >= 0.5).float())
        mi = scatter(self.sites.inner, F.relu(0.55 - inner))
        mo = scatter(self.sites.outer, F.relu(out - 0.45))

        def blur(x, sigma):
            return cv2.GaussianBlur(x.astype(np.float32), (0, 0), sigma / GRID)

        ins = cv2.distanceTransform(
            (mask_np > 0.5).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        outs = cv2.distanceTransform(
            (mask_np < 0.5).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        sdf = np.where(mask_np > 0.5, ins - 0.5, -outs + 0.5) * GRID
        band = np.abs(sdf) <= 24.0
        fields = [
            np.ones_like(sdf),
            blur(soft, 8),
            blur(soft, 24),
            blur(soft, 64),
            blur(miss, 16),
            -blur(extra, 16),
            blur(e_in, 10),
            -blur(e_out, 10),
            blur(mi, 10),
            -blur(mo, 10),
            blur(small(((hi >= 0.5) != (lo >= 0.5)).float()), 16),
            blur(target_np - mask_np, 8),
        ]
        if self.dct:
            fields, _ = dct_fields(*band.shape, GRID)
        if not band.any():
            raise ValueError("No editable boundary")
        basis = []
        for x in fields:
            scale = max(float(np.percentile(np.abs(x[band]), 99)), 1.0e-6)
            basis.append(np.clip(x / scale, -1, 1) * band)
        self.basis = torch.from_numpy(np.stack(basis)).to(self.device)
        self.sdf = torch.from_numpy(sdf.astype(np.float32)).to(self.device)
        self.band = torch.from_numpy(band).to(self.device)
        assert torch.equal((self.sdf >= 0).float(), self.mask)
        self.cached = True

    @torch.no_grad()
    def candidate(self, coeff):
        self.features()
        coeff = torch.as_tensor(coeff, dtype=torch.float32, device=self.device)
        displacement = torch.einsum("c,chw->hw", coeff, self.basis).clamp(-16, 16)
        return torch.where(self.band, (self.sdf + displacement >= 0).float(), self.mask)

    def commit(self, candidate, m, outputs):
        self.mask = candidate
        self.current = m
        self.outputs = outputs
        self.cached = None
        self.accepted += 1
