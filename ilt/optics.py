"""Compiled checkpoint positions and independent full-resolution verification."""

import torch
from torch.nn import functional as F
from pylitho import exact
from pyilt import evaluation as official


def resize(x, size):
    return F.interpolate(x[None, None], size=size, mode="nearest")[0, 0]


class OfficialSites:
    """Compile the exact official sample positions and +/-15 pixel tolerance."""

    def __init__(self, target):
        self.vposes, self.hposes = official.boundaries(target)
        cpu, inner, outer = target.detach().cpu(), [], []
        for axis, poses in ((0, self.vposes), (1, self.hposes)):
            for segment in poses.detach().cpu().tolist():
                start = [int(segment[0][0]), int(segment[1][0])]
                end = [int(segment[0][1]), int(segment[1][1])]
                center = [(start[i] + end[i]) // 2 for i in (0, 1)]
                if end[axis] - start[axis] <= official.MIN_EPE_CHECK_LENGTH:
                    samples = [center]
                else:
                    values = sorted(
                        set(
                            range(
                                start[axis] + official.EPE_CHECK_START_INTERVEL,
                                center[axis] + 1,
                                official.EPE_CHECK_INTERVEL,
                            )
                        )
                        | set(
                            range(
                                end[axis] - official.EPE_CHECK_START_INTERVEL,
                                center[axis],
                                -official.EPE_CHECK_INTERVEL,
                            )
                        )
                    )
                    samples = []
                    for value in values:
                        point = start.copy()
                        point[axis] = value
                        samples.append(point)
                normal = 1 - axis
                plus, minus = samples[0].copy(), samples[0].copy()
                plus[normal] += 1
                minus[normal] -= 1
                if not all(
                    0 <= p[0] < target.shape[0] and 0 <= p[1] < target.shape[1]
                    for p in (plus, minus)
                ):
                    raise ValueError("EPE orientation sample outside image")
                delta = int(cpu[plus[0], plus[1]]) - int(cpu[minus[0], minus[1]])
                if delta not in (-1, 1):
                    raise ValueError("Ambiguous official EPE orientation")
                for point in samples:
                    a, b = point.copy(), point.copy()
                    a[normal] += delta * official.EPE_CONSTRAINT
                    b[normal] -= delta * official.EPE_CONSTRAINT
                    if not all(
                        0 <= p[0] < target.shape[0] and 0 <= p[1] < target.shape[1]
                        for p in (a, b)
                    ):
                        raise ValueError("Official EPE sample outside image")
                    inner.append(a)
                    outer.append(b)
        self.inner = torch.tensor(
            inner, device=target.device, dtype=torch.long
        ).reshape(-1, 2)
        self.outer = torch.tensor(
            outer, device=target.device, dtype=torch.long
        ).reshape(-1, 2)

    def values(self, printed):
        return (
            printed[self.inner[:, 0], self.inner[:, 1]],
            printed[self.outer[:, 0], self.outer[:, 1]],
        )

    def margin(self, printed):
        inside, outside = self.values(printed)
        return (F.relu(0.55 - inside).sum() + F.relu(outside - 0.45).sum()) / 0.1


class NativeLithography:
    """Re-evaluate with the unfused simulator and original EPE checker."""

    def __init__(self, config="./config/lithosimple.txt"):
        self.oracle = exact.LithoSim(config)
        self.config = self.oracle._config
        self.conditions = [
            ("focus", "DoseNom"),
            ("focus", "DoseMax"),
            ("defocus", "DoseMin"),
        ]

    @torch.no_grad()
    def metrics(self, grid, target, sites):
        mask = resize((grid >= 0.5).float(), target.shape)
        nominal, maximum, minimum = self.oracle(mask)
        binary = (nominal >= 0.5).float()
        ein, eout, _ = official.epecheck(binary, target, sites.vposes, sites.hposes)
        inside, outside = sites.values(nominal)
        if int((inside < 0.5).sum() + (outside >= 0.5).sum()) != ein + eout:
            raise RuntimeError("Compiled EPE sites disagree with official checker")
        return dict(
            epe=float(ein + eout),
            l2=float((binary - target).square().sum()),
            pvband=float(((maximum >= 0.5) != (minimum >= 0.5)).sum()),
            fp=float(((binary > 0.5) & (target < 0.5)).sum()),
            fn=float(((binary < 0.5) & (target > 0.5)).sum()),
        )
