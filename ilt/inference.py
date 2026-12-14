"""Greedy rollout with the frozen paper policy."""

import torch, time
from .fast_inference import actor_logits


def start(model, target):
    env = model.env
    obs, _ = env.reset(target_image=target)
    info = dict(
        loss=float(env.last_l2loss_t),
        epe_proxy=float(env.last_epe_score_t),
        pvband=float(env.last_pvband_t),
        sidelobe=float(env.last_sidelobe_t),
    )
    return dict(
        state=torch.stack(obs).unsqueeze(0),
        best=env.img_mask.clone(),
        cost=model._composite_cost(info),
        beststep=0,
        patience=0,
        trace=[],
        initial=info,
    )


def decide(model, run, fast):
    logits = (
        actor_logits(model.policy, run["state"])
        if fast
        else model.policy(run["state"])[0]
    )
    legal = model.env.action_mask.bool()
    return int(
        torch.nan_to_num(logits.masked_fill(~legal[None], -1e4), nan=-1e4).argmax(1)
    )


def advance(model, run, action, step):
    env = model.env
    obs, _, term, trunc, info = env.step(action)
    cost = model._composite_cost(info)
    if env.is_l2_safe(info["loss"]) and cost < run["cost"]:
        run.update(best=env.img_mask.clone(), cost=cost, beststep=step, patience=0)
    else:
        run["patience"] += 1
    run["state"] = torch.stack(obs).unsqueeze(0)
    run["trace"].append(
        dict(
            step=step,
            action=action,
            info={k: info[k] for k in ("loss", "epe_proxy", "pvband", "sidelobe")},
            cost=cost,
            beststep=run["beststep"],
            patience=run["patience"],
        )
    )
    return term or trunc or run["patience"] >= 60


@torch.no_grad()
def run_one(model, target, fast=False, limit=500, legacy_diagnostics=True):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    run = start(model, target)
    for step in range(1, limit + 1):
        action = decide(model, run, fast)
        if legacy_diagnostics:
            # Original evaluator reads these per step for action counts/assertion.
            assert bool(model.env.action_mask[action])
        if advance(model, run, action, step):
            break
    torch.cuda.synchronize()
    run["seconds"] = time.perf_counter() - begin
    return run
