"""Seven-channel PPO environment, U-Net actor/critic and training-time selection."""

import os
from contextlib import contextmanager

import cv2
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


DDP_ENABLED = "LOCAL_RANK" in os.environ
if DDP_ENABLED:
    LOCAL_RANK = int(os.environ["LOCAL_RANK"])
    RANK = int(os.environ["RANK"])
    WORLD_SIZE = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(LOCAL_RANK)
    DEVICE = torch.device("cuda", LOCAL_RANK)
    dist.init_process_group(backend="gloo", rank=RANK, world_size=WORLD_SIZE)
    print(
        f"[DDP INIT] RANK={RANK} | LOCAL_RANK={LOCAL_RANK} | WORLD_SIZE={WORLD_SIZE} | "
        f"DEVICE={DEVICE} | GPU={torch.cuda.get_device_name(LOCAL_RANK)}",
        flush=True,
    )
else:
    RANK = 0
    LOCAL_RANK = 0
    WORLD_SIZE = 1
    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    DEVICE = torch.device(os.environ.get("PPO_DEVICE", default_device))

import pycommon.settings as _pycommon_settings

_pycommon_settings.DEVICE = DEVICE

REALTYPE = torch.float32

import pylitho.exact as litho
from collections import deque
import random

PPO_SEED = int(os.environ.get("PPO_SEED", "20261017"))
random.seed(PPO_SEED + RANK)
np.random.seed(PPO_SEED + RANK)
torch.manual_seed(PPO_SEED + RANK)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(PPO_SEED + RANK)

from pyilt.evaluation import EPEChecker

FLIP_SIZE = 1  # Radius on the action grid, giving a 3 x 3 window.
MAX_TIMESTEP = 500

RUN_MAX_PATIENCE = int(60)

INIT_BIAS = int(0)

FLIP_CONSISTENCE = 1
RECENT_ACTION_NUM = 32
RECENT_ACTION_DILATION = 3
REWARD_CLIP = 3.0

FULL_SIZE = (2048, 2048)
KERNEL_SIZE = (256, 256)

PPO_EPOCHS = 2
BATCH_SIZE = 64
GAMMA = 0.95
GAE_LAMBDA = 0.95
CLIP_PARAM = 0.2
ENTROPY_COEF = 0.002
VF_COEF = 0.5

THRESH = 0.5
GOAL_REWARD = 20.0

EPISODE = int(os.environ.get("PPO_EPISODE", "100"))
VAL_EPISODE = int(os.environ.get("PPO_VAL_EPISODE", "20"))
EPOCH = 50
PATIENCE = 100

LEARNING_RATE = 0.0001

L2_SAFE_RATIO = 1.05
L2_PENALTY_MULT = 3.0
BREAK_PENALTY = 1.0
REWARD_CLIP_NEG = 3.0
REWARD_CLIP_POS = 3.0

INTERIOR_PROTECT_DIST = 1.0
PV_SIDELOBE_LIMIT = 2.0
CHECKPOINT_VERSION = 2

COST_W_L2 = 1.0
COST_W_EPE = 1.0
COST_W_PV = 0.3
COST_W_SIDELOBE = 0.5

SEL_REF_L2 = 22000.0
SEL_REF_EPE = 3.4
SEL_REF_PV = 10500.0
SEL_REF_SIDE = 45.0

SEL_SIDE_TERM_CAP = 5.0

NORM_MOMENTUM = 0.99
NORM_FLOOR_RATIO = 0.05
NORM_EPS = 1e-3


class RunningScale:
    def __init__(
        self, momentum=NORM_MOMENTUM, floor_ratio=NORM_FLOOR_RATIO, eps=NORM_EPS
    ):
        self.momentum = momentum
        self.floor_ratio = floor_ratio
        self.eps = eps
        self.mean = None
        self.var = 0.0

    def update(self, x):
        x = float(x)
        if self.mean is None:
            self.mean = x
            self.var = 0.0
            return
        prev_mean = self.mean
        self.mean = self.momentum * self.mean + (1.0 - self.momentum) * x
        self.var = self.momentum * self.var + (1.0 - self.momentum) * (
            x - prev_mean
        ) * (x - self.mean)

    @property
    def std(self):
        if self.mean is None:
            return 1.0
        return max(self.var**0.5, self.floor_ratio * abs(self.mean), self.eps)

    def state_dict(self):
        return dict(
            mean=self.mean,
            var=self.var,
            momentum=self.momentum,
            floor_ratio=self.floor_ratio,
            eps=self.eps,
        )

    def load_state_dict(self, state):
        self.mean = None if state["mean"] is None else float(state["mean"])
        self.var = max(float(state["var"]), 0.0)
        self.momentum = float(state.get("momentum", self.momentum))
        self.floor_ratio = float(state.get("floor_ratio", self.floor_ratio))
        self.eps = float(state.get("eps", self.eps))


def build_sraf_geometry(target, distance):
    """0=ambiguous/invalid, 1=horizontal, 2=vertical; cached per target."""
    from scipy.ndimage import distance_transform_edt

    t = (target.detach().cpu().numpy() > 0.5).astype(np.uint8)
    if not t.any() or t.all():
        return torch.zeros_like(target, dtype=torch.uint8)
    _, nearest = distance_transform_edt(1 - t, return_indices=True)
    gx = np.abs(cv2.Sobel(t.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(t.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
    nx, ny = gx[tuple(nearest)], gy[tuple(nearest)]
    orientation = np.zeros_like(t)
    orientation[(ny > 1.5 * nx) & (ny > 0)] = 1
    orientation[(nx > 1.5 * ny) & (nx > 0)] = 2
    d = distance.detach().cpu().numpy()
    band = (t == 0) & (d >= 5.0) & (d <= 11.0)
    result = np.zeros_like(t)
    for code, shape in ((1, (2, 10)), (2, (10, 2))):
        valid = (
            cv2.erode(
                (band & (orientation == code)).astype(np.uint8),
                np.ones(shape, np.uint8),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 0
        )
        result[valid] = code
    return torch.as_tensor(result, device=target.device)


def sraf_legal_centers(mask, target, geometry, sraf_mask):
    """Add or delete an entire isolated 2x10/10x2 bar, never a partial stripe."""
    m = (mask.detach().cpu().numpy() > 0.5).astype(np.uint8)
    s = (sraf_mask.detach().cpu().numpy() > 0.5).astype(np.uint8)

    empty_with_moat = cv2.dilate(m, np.ones((3, 3), np.uint8)) == 0
    g = geometry.detach().cpu().numpy()
    allowed = np.zeros_like(m, dtype=bool)
    for code, shape in ((1, (2, 10)), (2, (10, 2))):
        kernel = np.ones(shape, np.uint8)
        can_add = (
            cv2.erode(
                empty_with_moat.astype(np.uint8),
                kernel,
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 0
        )
        can_remove = (
            cv2.erode(s, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        )
        allowed |= (g == code) & (can_add | can_remove)
    return torch.as_tensor(allowed, device=mask.device)


def sraf_bounds(cx, cy, code):
    if code == 1:
        return cy - 1, cy + 1, cx - 5, cx + 5
    return cy - 5, cy + 5, cx - 1, cx + 1


def img_transfer(
    img,
    x,
    y,
    dist_map=None,
    protected_mask=None,
    sraf_geometry=None,
    target=None,
    sraf_mask=None,
):
    h, w = img.shape
    if isinstance(x, (int, float, np.integer)):
        x, y = [int(x)], [int(y)]
    elif torch.is_tensor(x):
        x, y = x.flatten().tolist(), y.flatten().tolist()
    elif isinstance(x, np.ndarray):
        x, y = x.flatten().tolist(), y.flatten().tolist()

    for cx, cy in zip(x, y):
        is_far_sraf = dist_map is not None and dist_map[cy, cx] >= 4.5
        if is_far_sraf:
            if sraf_geometry is None or target is None or sraf_mask is None:
                raise ValueError("Far-field actions require geometry and SRAF state")
            code = int(sraf_geometry[cy, cx])
            if code == 0 or not bool(
                sraf_legal_centers(img, target, sraf_geometry, sraf_mask)[cy, cx]
            ):
                continue
            y_min, y_max, x_min, x_max = sraf_bounds(cx, cy, code)
            region = img[y_min:y_max, x_min:x_max]
            new_val = 1.0 - img[cy, cx]
            region.fill_(float(new_val))
            sraf_mask[y_min:y_max, x_min:x_max].fill_(float(new_val))
        else:
            current_flip_size = FLIP_SIZE
            y_min = max(0, cy - current_flip_size)
            y_max = min(h, cy + current_flip_size + 1)
            x_min = max(0, cx - current_flip_size)
            x_max = min(w, cx + current_flip_size + 1)

            region = img[y_min:y_max, x_min:x_max]
            new_val = 1.0 - img[cy, cx] if FLIP_CONSISTENCE else 1.0 - region
            protected = torch.zeros_like(region, dtype=torch.bool)
            if protected_mask is not None:
                protected |= protected_mask[y_min:y_max, x_min:x_max]
            if dist_map is not None:
                protected |= dist_map[y_min:y_max, x_min:x_max] >= 4.5
            if sraf_mask is not None:
                moat = F.max_pool2d(sraf_mask[None, None], 3, 1, 1)[0, 0] > 0
                protected |= moat[y_min:y_max, x_min:x_max]
            region.copy_(torch.where(protected, region, new_val))
    return img


def resize_2d_tensor(tensor, height, width, binary=True):
    tensor = tensor.unsqueeze(0).unsqueeze(0).float()
    current_h = tensor.shape[2]
    if height > current_h:
        resized_tensor = F.interpolate(tensor, size=(height, width), mode="nearest")
    else:
        scale = current_h // height
        resized_tensor = F.avg_pool2d(tensor, kernel_size=scale, stride=scale)

    resized_tensor = resized_tensor.squeeze(0).squeeze(0)

    if binary is True:
        resized_tensor[resized_tensor > 0.5] = 1.0
        resized_tensor[resized_tensor <= 0.5] = 0.0

    return resized_tensor


class ILTEnv(gym.Env):
    """Edit a coarse binary mask and score its print on the native grid."""

    metadata = {"render.modes": ["rgb_array"]}

    def __init__(self, target_image, kernel_size=KERNEL_SIZE):
        super(ILTEnv, self).__init__()
        self.action_space = spaces.Discrete(kernel_size[0] * kernel_size[1])
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(7, kernel_size[0], kernel_size[1]),
            dtype=np.float32,
        )
        self.kernel_size = kernel_size
        self.img_size = FULL_SIZE
        self.litho = litho.LithoSim("./config/lithosimple.txt")
        self.thresh = THRESH

        self.set_curriculum_progress(0.0)
        self.lambda_epe = 2.0
        self.goal_reward = GOAL_REWARD
        self.max_timestep = MAX_TIMESTEP

        self.scale_l2 = RunningScale()
        self.scale_epe = RunningScale()
        self.scale_pv = RunningScale()
        self.scale_sidelobe = RunningScale(eps=1.0)
        self.update_scales = True

        self.action_history = deque([], maxlen=RECENT_ACTION_NUM)

        self.reset(target_image=target_image)

    def set_curriculum_progress(self, progress):
        self.w_l2 = 1.0
        self.w_epe = 1.0
        self.w_pvband = 0.3
        self.w_sidelobe = 0.5

    def reward_scales(self):
        return {
            name: getattr(self, "scale_" + name)
            for name in ("l2", "epe", "pv", "sidelobe")
        }

    @contextmanager
    def frozen_scales(self):
        previous = self.update_scales
        self.update_scales = False
        try:
            yield
        finally:
            self.update_scales = previous

    def is_l2_safe(self, loss):
        return float(loss) <= self.base_l2 * L2_SAFE_RATIO

    def compute_distance_map(self, target_tensor_256):
        target_np = (target_tensor_256.cpu().numpy() * 255).astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        dilation = cv2.dilate(target_np, kernel, iterations=1)
        erosion = cv2.erode(target_np, kernel, iterations=1)
        boundary = dilation - erosion

        dist_bg = np.where(boundary > 0, 0, 1).astype(np.uint8)
        dist_map = cv2.distanceTransform(dist_bg, cv2.DIST_L2, 5)
        return torch.tensor(dist_map, dtype=torch.float32, device=DEVICE)

    def get_recent_action_map(self):
        recent = torch.zeros(
            self.kernel_size, dtype=torch.float32, device=self.target.device
        )
        history = list(self.action_history)
        n = len(history)
        for i, action in enumerate(history):
            y, x = divmod(int(action), self.kernel_size[1])
            recent[y, x] = float(i + 1) / max(n, 1)
        return recent

    def generate_action_mask(self, base_tensor=None):
        """Restrict edits to legal sites, excluding recent centers when possible."""

        OPC_MAX_DIST = 3.5
        ERROR_BOUND_DIST = 4.5

        dist_map = self.target_dist_map_256

        opc_base_zone = dist_map <= OPC_MAX_DIST

        if hasattr(self, "contour"):
            raw_error = (torch.abs(self.target - self.contour) > 0.1).float()

            pooled_error = (
                F.max_pool2d(
                    raw_error.unsqueeze(0).unsqueeze(0),
                    kernel_size=5,
                    stride=1,
                    padding=2,
                )[0, 0]
                > 0
            )

            bounded_error_zone = pooled_error & (dist_map <= ERROR_BOUND_DIST)
        else:
            bounded_error_zone = torch.zeros_like(opc_base_zone)

        opc_zone = opc_base_zone | bounded_error_zone

        sraf_candidate_zone = torch.zeros_like(opc_base_zone, dtype=torch.bool)

        legal_sraf = sraf_legal_centers(
            self.mask, self.target, self.sraf_geometry, self.sraf_mask
        )
        sraf_candidate_zone &= legal_sraf

        sraf_moat = F.max_pool2d(self.sraf_mask[None, None], 3, 1, 1)[0, 0] > 0
        opc_blocked = F.max_pool2d(sraf_moat.float()[None, None], 3, 1, 1)[0, 0] > 0
        action_mask = (
            opc_zone & (dist_map < 4.5) & (~opc_blocked)
        ) | sraf_candidate_zone

        interior_protect = (self.target > 0.5) & (dist_map > INTERIOR_PROTECT_DIST)
        action_mask = action_mask & (~interior_protect)

        if hasattr(self, "action_history") and len(self.action_history) > 0:
            recent = torch.zeros_like(action_mask, dtype=torch.float32)
            for action in self.action_history:
                y, x = divmod(int(action), self.kernel_size[1])
                recent[y, x] = 1.0

            k = RECENT_ACTION_DILATION
            recent_region = (
                F.max_pool2d(
                    recent[None, None], kernel_size=k, stride=1, padding=k // 2
                )[0, 0]
                > 0
            )

            candidate = action_mask & (~recent_region)

            if candidate.sum() > 64:
                action_mask = candidate

        if action_mask.sum() == 0:
            action_mask = opc_base_zone & (~interior_protect) & (~opc_blocked)
        if action_mask.sum() == 0:
            raise RuntimeError(
                "No legal near-field OPC action; far-field fallback disabled"
            )

        assert not bool((action_mask & (dist_map >= 4.5)).any())
        return action_mask.reshape(-1)

    def _compute_state_and_metrics(self):
        self.img_mask = (
            F.interpolate(
                self.mask.unsqueeze(0).unsqueeze(0).float(),
                size=self.img_size,
                mode="nearest",
            )
            .squeeze(0)
            .squeeze(0)
        )

        printedNom, printedMax, printedMin = self.litho(self.img_mask)

        self.printed_contour = printedNom
        self.binary_contour = (self.printed_contour >= self.thresh).float()

        binary_max = (printedMax >= self.thresh).float()
        binary_min = (printedMin >= self.thresh).float()
        pv_danger_2048 = (binary_max != binary_min).float()

        pv_t = pv_danger_2048.sum()

        self.pv_map_256 = (
            F.max_pool2d(
                pv_danger_2048.unsqueeze(0).unsqueeze(0),
                kernel_size=8,
                stride=8,
            )
            .squeeze(0)
            .squeeze(0)
        )

        self.aerial_resized = (
            F.avg_pool2d(
                self.printed_contour.unsqueeze(0).unsqueeze(0),
                kernel_size=8,
                stride=8,
            )
            .squeeze(0)
            .squeeze(0)
        )
        self.contour = (self.aerial_resized >= self.thresh).float()

        error_map = self.target - self.contour
        recent_action_map = self.get_recent_action_map()

        observation = [
            self.target,
            self.mask,
            self.aerial_resized,
            self.contour,
            self.pv_map_256,
            error_map,
            recent_action_map,
        ]

        l2loss_t = F.mse_loss(self.binary_contour, self.img_target, reduction="sum")

        img_256 = self.contour.unsqueeze(0).unsqueeze(0)
        dilation = F.max_pool2d(img_256, kernel_size=3, stride=1, padding=1)
        erosion = -F.max_pool2d(-img_256, kernel_size=3, stride=1, padding=1)
        boundary = (dilation - erosion).squeeze(0).squeeze(0)
        b_y, b_x = torch.where(boundary > 0)

        if len(b_y) == 0:
            epe_score_t = torch.tensor(100.0, device=DEVICE)
        else:
            main_edge_mask = self.target_dist_map_256[b_y, b_x] <= 5.0
            if main_edge_mask.sum() > 0:
                contour_to_target_epe = (
                    self.target_dist_map_256[b_y, b_x][main_edge_mask] * 8.0
                ).mean()
            else:
                contour_to_target_epe = torch.tensor(64.0, device=DEVICE)

            missed_target_ratio = (self.target * (1.0 - self.contour)).sum() / (
                self.target.sum() + 1e-6
            )

            epe_score_t = contour_to_target_epe + missed_target_ratio * 20.0

        sidelobe_mask = (
            (self.contour > 0.5)
            & (self.target < 0.5)
            & (self.target_dist_map_256 > 4.5)
        )
        sidelobe_area_t = sidelobe_mask.float().sum()

        if self.update_scales:
            self.scale_l2.update(l2loss_t)
            self.scale_epe.update(epe_score_t)
            self.scale_pv.update(pv_t)
            self.scale_sidelobe.update(sidelobe_area_t)

        return observation, l2loss_t, pv_t, epe_score_t, sidelobe_area_t

    @torch.no_grad()
    def reset(self, target_image=None, seed=None, options=None):
        super().reset(seed=seed)

        if target_image is not None:
            self.img_target = resize_2d_tensor(
                target_image, self.img_size[0], self.img_size[1]
            )
            self.target = resize_2d_tensor(
                self.img_target, self.kernel_size[0], self.kernel_size[1]
            )
            self.target_dist_map_256 = self.compute_distance_map(self.target)
            self.sraf_geometry = build_sraf_geometry(
                self.target, self.target_dist_map_256
            )
            self.protected_mask = (self.target > 0.5) & (
                self.target_dist_map_256 > INTERIOR_PROTECT_DIST
            )

        self.mask = self.target.clone()
        self.sraf_mask = torch.zeros_like(self.mask)

        if INIT_BIAS > 0:
            k = INIT_BIAS
            self.mask = F.max_pool2d(
                self.mask[None, None], kernel_size=2 * k + 1, stride=1, padding=k
            )[0, 0]
        elif INIT_BIAS < 0:
            k = -INIT_BIAS
            self.mask = -F.max_pool2d(
                -self.mask[None, None], kernel_size=2 * k + 1, stride=1, padding=k
            )[0, 0]
        self.mask = self.mask.clamp(0.0, 1.0)
        self.mask[self.protected_mask] = self.target[self.protected_mask]
        self.action_history.clear()
        self.timestep = 0

        observation, l2loss_t, pv_t, epe_score_t, sidelobe_area_t = (
            self._compute_state_and_metrics()
        )

        self.last_l2loss_t = l2loss_t
        self.last_pvband_t = pv_t
        self.last_epe_score_t = epe_score_t
        self.last_sidelobe_t = sidelobe_area_t

        self.base_l2 = max(float(l2loss_t), 1.0)
        self.base_epe = max(float(epe_score_t), 1.0)
        self.base_pv = max(float(pv_t), 1.0)
        self.base_sidelobe = float(sidelobe_area_t)

        self.best_l2 = float(l2loss_t)
        self.best_epe = float(epe_score_t)
        self.best_pv = float(pv_t)
        self.best_sidelobe = float(sidelobe_area_t)

        self.action_mask = self.generate_action_mask()

        return observation, {}

    @torch.no_grad()
    def step(self, action):
        self.timestep += 1

        if isinstance(action, (int, np.integer)):
            action_list = [action]
        elif torch.is_tensor(action):
            action_list = action.flatten().tolist()
        elif isinstance(action, np.ndarray):
            action_list = action.flatten().tolist()
        else:
            action_list = action

        x = [a % self.kernel_size[1] for a in action_list]
        y = [a // self.kernel_size[1] for a in action_list]

        self.mask = img_transfer(
            self.mask,
            x,
            y,
            dist_map=self.target_dist_map_256,
            protected_mask=self.protected_mask,
            sraf_geometry=self.sraf_geometry,
            target=self.target,
            sraf_mask=self.sraf_mask,
        )

        for a in action_list:
            self.action_history.append(int(a))

        s_l2, s_epe, s_pv, s_side = (
            scale.std for scale in self.reward_scales().values()
        )
        observation, l2loss_t, pv_t, epe_score_t, sidelobe_area_t = (
            self._compute_state_and_metrics()
        )

        delta_l2 = self.last_l2loss_t - l2loss_t
        delta_epe = self.last_epe_score_t - epe_score_t
        delta_pvband = self.last_pvband_t - pv_t
        delta_sidelobe = self.last_sidelobe_t - sidelobe_area_t

        pv_gate = float(sidelobe_area_t) <= PV_SIDELOBE_LIMIT

        self.best_l2 = min(self.best_l2, float(l2loss_t))
        self.best_epe = min(self.best_epe, float(epe_score_t))
        if pv_gate > 0:
            self.best_pv = min(self.best_pv, float(pv_t))
        self.best_sidelobe = min(self.best_sidelobe, float(sidelobe_area_t))

        n_l2 = float(delta_l2) / s_l2
        if n_l2 >= 0:
            reward_l2 = self.w_l2 * n_l2
        else:
            reward_l2 = self.w_l2 * L2_PENALTY_MULT * n_l2

        reward_epe = self.w_epe * float(delta_epe) / s_epe
        reward_pv = self.w_pvband * float(delta_pvband) / s_pv
        if not pv_gate:
            reward_pv = min(reward_pv, 0.0)
        reward_sidelobe = self.w_sidelobe * float(delta_sidelobe) / s_side

        l2_safe = self.is_l2_safe(l2loss_t)
        reward_break = 0.0
        if not l2_safe:
            reward_epe = min(reward_epe, 0.0)
            reward_pv = min(reward_pv, 0.0)
            reward_break = -BREAK_PENALTY

        reward_t = reward_l2 + reward_epe + reward_pv + reward_sidelobe + reward_break

        reward = float(np.clip(reward_t, -REWARD_CLIP_NEG, REWARD_CLIP_POS))

        terminated = False
        truncated = self.timestep >= self.max_timestep

        self.last_l2loss_t = l2loss_t
        self.last_epe_score_t = epe_score_t
        self.last_pvband_t = pv_t
        self.last_sidelobe_t = sidelobe_area_t

        info = {
            "loss": l2loss_t.item(),
            "epe_proxy": epe_score_t.item(),
            "pvband": pv_t.item(),
            "sidelobe": sidelobe_area_t.item(),
            "l2_safe": l2_safe,
            "pv_gate": pv_gate,
            "reward_l2": reward_l2,
            "reward_epe_proxy": reward_epe,
            "reward_pv": reward_pv,
            "reward_sidelobe": reward_sidelobe,
            "reward_break": reward_break,
        }

        self.action_mask = self.generate_action_mask()
        return observation, reward, terminated, truncated, info


class PPO_unet(nn.Module):
    """Shared convolutional encoder with spatial actor logits and a scalar critic."""

    def __init__(self):
        super().__init__()
        self.dconv_down1 = double_conv(7, 32)
        self.dconv_down2 = double_conv(32, 64)
        self.dconv_down3 = double_conv(64, 128)
        self.dconv_down4 = double_conv(128, 256)
        self.maxpool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.dconv_up3 = double_conv(128 + 256, 128)
        self.dconv_up2 = double_conv(64 + 128, 64)
        self.dconv_up1 = double_conv(32 + 64, 32)

        self.actor_logit_map = nn.Conv2d(32, 1, kernel_size=1)
        self.critic_head = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward_shared(self, x):
        conv1 = self.dconv_down1(x)
        x = self.maxpool(conv1)
        conv2 = self.dconv_down2(x)
        x = self.maxpool(conv2)
        conv3 = self.dconv_down3(x)
        x = self.maxpool(conv3)
        x = self.dconv_down4(x)
        x = self.upsample(x)
        x = torch.cat([x, conv3], dim=1)
        x = self.dconv_up3(x)
        x = self.upsample(x)
        x = torch.cat([x, conv2], dim=1)
        x = self.dconv_up2(x)
        x = self.upsample(x)
        x = torch.cat([x, conv1], dim=1)
        feat = self.dconv_up1(x)
        return feat

    def forward(self, state, action_masks=None, actions=None):
        feat = self.forward_shared(state)
        full_logits = self.actor_logit_map(feat).view(state.size(0), -1)
        value = self.critic_head(feat).squeeze(-1)
        if action_masks is not None and actions is not None:
            masked_logits = full_logits.masked_fill(~action_masks.bool(), -1e4)
            masked_logits = torch.nan_to_num(masked_logits, nan=-1e4)
            from torch.distributions import Categorical

            policy_dist = Categorical(logits=masked_logits)
            return policy_dist.log_prob(actions), value, policy_dist.entropy()
        return full_logits, value

    def get_value(self, x):
        feat = self.forward_shared(x)
        value = self.critic_head(feat)
        return value


def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
    )


class RolloutBuffer:
    def __init__(self):
        self.clear()

    def push(
        self,
        state,
        action,
        action_mask,
        logprob,
        reward,
        value,
        terminated,
        truncated,
        next_state,
    ):
        idx = len(self.rewards)

        if idx and not (self.terminated[-1] or self.truncated[-1]):
            self.next_states.pop(idx - 1, None)
        self.states.append(state.detach().cpu().to(torch.float16))
        self.actions.append(int(action))
        self.action_masks.append(action_mask.detach().cpu().bool())
        self.logprobs.append(float(logprob))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.terminated.append(bool(terminated))
        self.truncated.append(bool(truncated))
        self.next_states[idx] = next_state.detach().cpu().to(torch.float16)

    def clear(self):
        self.states, self.actions, self.action_masks = [], [], []
        self.logprobs, self.rewards, self.values = [], [], []
        self.terminated, self.truncated = [], []
        self.next_states = {}


class RLILT:
    def __init__(self, size=FULL_SIZE):
        self.buffer = RolloutBuffer()

        initial_img = np.zeros(FULL_SIZE, dtype=np.float32)
        initial_img[768:1280, 768:1280] = 1
        if DDP_ENABLED:
            initial_img = cv2.imread("work/MetalSet/target/cell7.png", -1)
            if initial_img is None:
                raise FileNotFoundError("Expected the MetalSet training corpus")
        initial_img = torch.tensor(initial_img, dtype=torch.float32, device=DEVICE)
        self.env = ILTEnv(initial_img, KERNEL_SIZE)
        self.epe_checker = EPEChecker(self.env.litho, THRESH, device=DEVICE)

        self.policy = PPO_unet().to(DEVICE)
        self.policy_ddp = (
            DDP(
                self.policy,
                device_ids=[LOCAL_RANK],
                output_device=LOCAL_RANK,
                broadcast_buffers=False,
            )
            if DDP_ENABLED
            else self.policy
        )
        self.optimizer = optim.Adam(self.policy.parameters(), lr=LEARNING_RATE)

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=EPOCH, eta_min=2e-5
        )
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float("inf")
        self.best_sel_cost = float("inf")

    def select_action(self, state, env):
        action_mask = env.action_mask.clone().bool()
        with torch.no_grad():
            from torch.distributions import Categorical

            full_logits, value = self.policy(state)
            masked_logits = full_logits.masked_fill(~action_mask.unsqueeze(0), -1e4)
            masked_logits = torch.nan_to_num(masked_logits, nan=-1e4)
            policy_dist = Categorical(logits=masked_logits)
            action = policy_dist.sample()
            log_prob = policy_dist.log_prob(action)
        return (
            int(action.item()),
            action_mask,
            float(log_prob.item()),
            float(value.item()),
        )

    def _composite_cost(self, info_dict):
        """Fixed selection scales, independent of the moving training statistics."""
        n_l2 = info_dict["loss"] / SEL_REF_L2
        n_epe = info_dict["epe_proxy"] / SEL_REF_EPE
        n_pv = info_dict["pvband"] / SEL_REF_PV
        n_side = max(info_dict.get("sidelobe", 0.0), 0.0) / SEL_REF_SIDE
        n_side = min(n_side, SEL_SIDE_TERM_CAP)
        return (
            COST_W_L2 * n_l2
            + COST_W_EPE * n_epe
            + COST_W_PV * n_pv
            + COST_W_SIDELOBE * n_side
        )

    def save(self, filenames):
        filename = filenames[0] if isinstance(filenames, list) else filenames
        save_dict = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "current_epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_loss": self.best_loss,
            "best_sel_cost": getattr(self, "best_sel_cost", float("inf")),
            "reward_scales": {
                name: scale.state_dict()
                for name, scale in self.env.reward_scales().items()
            },
        }
        torch.save(save_dict, filename)

    def run(self, target, info_require=False):
        was_training = self.policy.training
        try:
            with self.env.frozen_scales():
                return self._run_impl(target, info_require=info_require)
        finally:
            self.policy.train(was_training)

    def _run_impl(self, target, info_require=False):
        self.policy.eval()

        target = target.squeeze().to(DEVICE)
        if target.max() > 1.0:
            target = target / 255.0

        obs_list, _ = self.env.reset(target_image=target)
        state = torch.stack(obs_list).unsqueeze(0)

        init_l2 = float(self.env.last_l2loss_t)
        init_epe = float(self.env.last_epe_score_t)
        init_pv = float(self.env.last_pvband_t)
        init_sidelobe = float(getattr(self.env, "last_sidelobe_t", 0.0))
        init_mask = self.env.img_mask.clone()

        calc_composite_cost = self._composite_cost

        init_info = {
            "loss": init_l2,
            "epe_proxy": init_epe,
            "pvband": init_pv,
            "sidelobe": init_sidelobe,
        }

        min_cost = calc_composite_cost(init_info)
        best_l2_loss = init_l2
        best_epe = init_epe
        best_pvband = init_pv
        best_mask = init_mask.clone()

        MAX_PATIENCE = RUN_MAX_PATIENCE
        patience_counter = 0

        for idx in range(MAX_TIMESTEP):
            with torch.no_grad():
                action_mask = self.env.action_mask.clone().bool()
                full_logits, _ = self.policy(state)

                masked_logits = full_logits.masked_fill(~action_mask.unsqueeze(0), -1e4)
                masked_logits = torch.nan_to_num(masked_logits, nan=-1e4)

                global_action = int(torch.argmax(masked_logits, dim=1).item())

            next_obs_list, reward, terminated, truncated, info = self.env.step(
                global_action
            )

            is_l2_safe = self.env.is_l2_safe(info["loss"])

            current_cost = calc_composite_cost(info)
            if is_l2_safe and (current_cost < min_cost):
                min_cost = current_cost
                best_l2_loss = info["loss"]
                best_epe = info["epe_proxy"]
                best_pvband = info["pvband"]
                best_mask = self.env.img_mask.clone()
                patience_counter = 0
            else:
                patience_counter += 1

            state = torch.stack(next_obs_list).unsqueeze(0)

            if terminated or truncated or patience_counter >= MAX_PATIENCE:
                break

        init_cost = calc_composite_cost(init_info)
        if not self.env.is_l2_safe(best_l2_loss) or (min_cost >= init_cost):
            best_mask = init_mask
            best_l2_loss = init_l2
            best_epe = init_epe
            best_pvband = init_pv
            min_cost = init_cost

        if info_require:
            return best_mask, best_l2_loss, best_epe, best_pvband, min_cost
        else:
            return best_mask.to(DEVICE)
