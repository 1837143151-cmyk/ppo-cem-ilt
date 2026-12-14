"""Inference-only adapter. Original model/checkpoint/training files stay unchanged.

Only install on a dedicated evaluation model with frozen reward scales.
Optics, observations, scalar cost, safety threshold and stopping rule are unchanged.
"""

import types
import torch
import torch.nn.functional as F


def actor_logits(policy, state):
    features = policy.forward_shared(state)
    return policy.actor_logit_map(features).view(state.size(0), -1)


def recent_map(env):
    # A repeated location must keep its LAST weight, as in the original loop.
    history = list(env.action_history)
    values = {
        int(a): float(i + 1) / max(len(history), 1) for i, a in enumerate(history)
    }
    result = torch.zeros(env.kernel_size, device=env.target.device)
    if values:
        indices = torch.tensor(list(values), dtype=torch.long, device=result.device)
        weights = torch.tensor(
            list(values.values()), dtype=result.dtype, device=result.device
        )
        result.view(-1).index_copy_(0, indices, weights)
    env._fast_recent = result
    return result


def erode_zero(value, shape):
    # Match OpenCV even-kernel anchor floor(k/2), and BORDER_CONSTANT=0.
    h, w = shape
    padded = F.pad(value, (w // 2, w - 1 - w // 2, h // 2, h - 1 - h // 2), value=0.0)
    return -F.max_pool2d(-padded, shape, stride=1)


def legal_centers(mask, geometry, sraf_mask):
    empty = 1.0 - F.max_pool2d(mask[None, None], 3, 1, 1)
    inputs = torch.cat((empty, sraf_mask[None, None]), dim=1)
    horizontal = erode_zero(inputs, (2, 10))[0] > 0
    vertical = erode_zero(inputs, (10, 2))[0] > 0
    return ((geometry == 1) & (horizontal[0] | horizontal[1])) | (
        (geometry == 2) & (vertical[0] | vertical[1])
    )


def action_mask(env):
    if not hasattr(env, "_fast_geometry_cpu"):
        # Immutable geometry is copied ONCE per reset, not once per action.
        env._fast_geometry_cpu = env.sraf_geometry.cpu().numpy()
        env._fast_near_cpu = (env.target_dist_map_256 < 4.5).cpu().numpy()
        d = env.target_dist_map_256
        env._fast_base = d <= 3.5
        env._fast_error_band = d <= 4.5
        env._fast_near = d < 4.5
        env._fast_interior = (env.target > 0.5) & (
            d > env._fast_module.INTERIOR_PROTECT_DIST
        )
        env._fast_envelope = (d >= 5.0) & (d <= 11.0) & (env.target < 0.5)
        if env._fast_opc:
            env._fast_envelope = torch.zeros_like(env._fast_envelope)
        if env._fast_outer:
            env._fast_envelope |= (env.sraf_geometry > 0) & (d > 11.0)
    error = (torch.abs(env.target - env.contour) > 0.1).float()
    bounded = (
        F.max_pool2d(error[None, None], 5, 1, 2)[0, 0] > 0
    ) & env._fast_error_band
    sraf = legal_centers(env.mask, env.sraf_geometry, env.sraf_mask)
    env._fast_legal_sraf = sraf
    env._fast_moat = F.max_pool2d(env.sraf_mask[None, None], 3, 1, 1)[0, 0] > 0
    blocked = F.max_pool2d(env._fast_moat.float()[None, None], 3, 1, 1)[0, 0] > 0
    allowed = (
        ((env._fast_base | bounded) & env._fast_near & ~blocked)
        | (env._fast_envelope & sraf)
    ) & ~env._fast_interior
    if env.action_history:
        k = env._fast_module.RECENT_ACTION_DILATION
        recent = (
            F.max_pool2d((env._fast_recent > 0).float()[None, None], k, 1, k // 2)[0, 0]
            > 0
        )
        candidate = allowed & ~recent
        allowed = torch.where(candidate.sum() > 64, candidate, allowed)
    fallback = env._fast_base & ~env._fast_interior & ~blocked
    allowed = torch.where(allowed.sum() == 0, fallback, allowed)
    if env._fast_opc:
        if not bool(allowed.any()):
            raise RuntimeError(
                "No legal near-field OPC action; far-field fallback disabled"
            )
    else:
        allowed = torch.where(allowed.sum() == 0, torch.ones_like(allowed), allowed)
    return allowed.reshape(-1)


def apply_selected_action(env, action):
    """Only accepts an action selected from this state's env.action_mask.

    The runner enforces this contract. No intervening mask mutation is allowed.
    This avoids a second full legality computation for an already checked SRAF.
    """
    module = env._fast_module
    y, x = divmod(int(action), env.kernel_size[1])
    if not env._fast_near_cpu[y, x]:
        code = int(env._fast_geometry_cpu[y, x])
        if code == 0 or not bool(env._fast_legal_sraf[y, x]):
            # Match original fallback: a far action without geometry is a no-op.
            return
        ymin, ymax, xmin, xmax = module.sraf_bounds(x, y, code)
        value = 1.0 - env.mask[y, x]
        env.mask[ymin:ymax, xmin:xmax].copy_(value.expand(ymax - ymin, xmax - xmin))
        env.sraf_mask[ymin:ymax, xmin:xmax].copy_(
            value.expand(ymax - ymin, xmax - xmin)
        )
    else:
        size = module.FLIP_SIZE
        ymin, ymax = max(0, y - size), min(env.mask.shape[0], y + size + 1)
        xmin, xmax = max(0, x - size), min(env.mask.shape[1], x + size + 1)
        region = env.mask[ymin:ymax, xmin:xmax]
        value = 1.0 - env.mask[y, x] if module.FLIP_CONSISTENCE else 1.0 - region
        protected = (
            env.protected_mask[ymin:ymax, xmin:xmax]
            | ~env._fast_near[ymin:ymax, xmin:xmax]
            | env._fast_moat[ymin:ymax, xmin:xmax]
        )
        region.copy_(torch.where(protected, region, value))


def inference_step(env, action):
    if env.update_scales:
        raise RuntimeError("Fast step is evaluation-only; freeze reward scales first.")
    env.timestep += 1
    apply_selected_action(env, action)
    env.action_history.append(int(action))
    observation, l2, pv, epe, side = env._compute_state_and_metrics()
    # One transfer retains the original float32 values and Python-double cost.
    losses = torch.stack((l2, epe, pv, side)).cpu().tolist()
    info = dict(zip(("loss", "epe_proxy", "pvband", "sidelobe"), losses))
    env.last_l2loss_t, env.last_epe_score_t = l2, epe
    env.last_pvband_t, env.last_sidelobe_t = pv, side
    env.best_l2 = min(env.best_l2, losses[0])
    env.best_epe = min(env.best_epe, losses[1])
    if losses[3] <= env._fast_module.PV_SIDELOBE_LIMIT:
        env.best_pv = min(env.best_pv, losses[2])
    env.best_sidelobe = min(env.best_sidelobe, losses[3])
    env.action_mask = env.generate_action_mask()
    # Reward is deliberately absent: no reward is used by greedy PPO evaluation.
    return observation, None, False, env.timestep >= env.max_timestep, info


def install(model, module, outer=False, opc=False):
    env = model.env
    assert module.KERNEL_SIZE == (256, 256)
    assert module.MAX_TIMESTEP == 500
    env.update_scales = False
    env._fast_module, env._fast_outer, env._fast_opc = module, outer, opc
    original_reset = env.reset

    def reset(self, *args, **kwargs):
        for key in list(vars(self)):
            if key.startswith("_fast_") and key not in (
                "_fast_module",
                "_fast_outer",
                "_fast_opc",
            ):
                delattr(self, key)
        return original_reset(*args, **kwargs)

    env.reset = types.MethodType(reset, env)
    env.get_recent_action_map = types.MethodType(recent_map, env)
    env.generate_action_mask = types.MethodType(action_mask, env)
    env.step = types.MethodType(inference_step, env)
    return model
