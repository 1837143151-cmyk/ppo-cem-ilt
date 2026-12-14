"""8x8 regional proposals for the original twelve-field CEM. No PPO training."""

import numpy as np
import torch


PV_WEIGHT = 0.1
KEYS = ("l2", "epe", "pvband")


def binary_mask_key(mask):
    """Exact packed bits of the mask sent to lithography; no hash collisions."""
    binary = mask.detach().to("cpu", dtype=torch.uint8).numpy().reshape(-1)
    return np.packbits(binary).tobytes()


def diverse_elite_indices(ranked_indices, ranks, mask_keys, count=4):
    """Prefer distinct masks within each feasibility class, then duplicates."""
    selected = []
    selected_set = set()
    seen_masks = set()
    for infeasible in (False, True):
        group = [int(i) for i in ranked_indices if ranks[i][0] == infeasible]
        for unique_only in (True, False):
            for i in group:
                if i in selected_set or (unique_only and mask_keys[i] in seen_masks):
                    continue
                selected.append(i)
                selected_set.add(i)
                seen_masks.add(mask_keys[i])
                if len(selected) == count:
                    return selected
    raise AssertionError("Fewer candidates than elite slots")


def local_metrics(env, outputs, metrics, tiles=8):
    nom, hi, lo = outputs
    n = tiles
    h, w = nom.shape
    assert h % n == w % n == 0

    def areas(binary):
        return (
            binary.reshape(n, h // n, n, w // n)
            .sum((1, 3), dtype=torch.float32)
            .flatten()
        )

    epe = torch.zeros(n * n, device=nom.device)
    inside, outside = env.sites.values(nom)
    for pts, bad in [
        (env.sites.inner, inside < 0.5),
        (env.sites.outer, outside >= 0.5),
    ]:
        ids = (pts[:, 0] // (h // n)) * n + pts[:, 1] // (w // n)
        epe.scatter_add_(0, ids, bad.float())
    parts = (
        torch.stack(
            [
                areas((nom >= 0.5) != (env.target >= 0.5)),
                epe,
                areas((hi >= 0.5) != (lo >= 0.5)),
            ],
            1,
        )
        .cpu()
        .numpy()
    )
    assert np.array_equal(parts.sum(0), [metrics[k] for k in KEYS])
    return parts


def score(l2, epe, pv, scales):
    return l2 / scales["l2"] + epe / scales["epe"] + PV_WEIGHT * pv / scales["pvband"]


def combine(donors, limit, scales, mode, regional_rng, tiles=8, price=0.0):
    """Select a donor per tile, then verify the proposed mask by full lithography."""
    stats = np.stack([d[1] for d in donors]).astype(np.float64)
    pv = stats[:, :, 2]
    cost = score(stats[:, :, 0], stats[:, :, 1], pv, scales)
    indices = np.arange(tiles * tiles)

    def choose(price):
        return np.argmin(cost + price * pv, axis=0)

    picks = (
        regional_rng.randint(len(donors), size=len(indices))
        if mode == "random"
        else choose(price)
    )
    if (
        mode in ("balanced", "strict", "loose")
        and pv[picks, indices].sum() > limit
        and pv.min(axis=0).sum() > limit
    ):
        picks = np.argmin(pv, axis=0)
    elif mode in ("balanced", "strict", "loose") and pv[picks, indices].sum() > limit:
        low, high = 0.0, 0.001
        while pv[choose(high), indices].sum() > limit:
            high *= 2
        picks = choose(high)
        for _ in range(24):
            mid = (low + high) / 2
            trial = choose(mid)
            if pv[trial, indices].sum() <= limit:
                high, picks = mid, trial
            else:
                low = mid
    n = tiles
    h, w = donors[0][0].shape
    blocks = torch.stack(
        [m.reshape(n, h // n, n, w // n).permute(0, 2, 1, 3) for m, _ in donors]
    )
    ids = torch.arange(n * n, device=blocks.device)
    chosen = blocks[torch.as_tensor(picks, device=blocks.device), ids // n, ids % n]
    return chosen.view(n, n, h // n, w // n).permute(0, 2, 1, 3).reshape(h, w), stats[
        picks, indices
    ].sum(0).tolist()


@torch.no_grad()
def refine_ppo(
    env,
    target,
    mask,
    initial,
    seed,
    max_candidate_forwards,
    scales,
    mode,
    search_pv_ratio=1.05,
    output_pv_ratio=1.025,
    reference_pv=None,
    blocks=4,
    disabled=(),
    tiles=8,
):
    """Return a verified mask and metrics. 'initial' contains the PPO metrics.

    env is the original 12D (16, 10) environment. max_candidate_forwards
    is an integer budget for new candidate simulations, independent of the
    cached PPO measurement and the one final official check.
    """
    if mode not in {
        "balanced",
        "field",
        "strict",
        "loose",
        "random",
        "fixed_price",
        "unpriced",
    }:
        raise ValueError(f"Unknown CEM variant: {mode}")
    if (
        int(max_candidate_forwards) != max_candidate_forwards
        or max_candidate_forwards < 0
    ):
        raise ValueError("max_candidate_forwards must be a nonnegative integer")
    if not 1 <= output_pv_ratio <= search_pv_ratio:
        raise ValueError("require 1 <= output_pv_ratio <= search_pv_ratio")
    env.reset(dict(mask=mask, target=target, metrics=initial))
    assert env.current == initial and env.forwards == 1
    strict = initial["pvband"] if reference_pv is None else reference_pv
    cap = search_pv_ratio * strict
    limit = max_candidate_forwards
    rng = np.random.RandomState(seed)
    regional_rng = np.random.RandomState(seed ^ 0x5EEDC0DE)
    field_slots = 16 if mode == "field" else 14

    def candidate_score(m):
        return score(m["l2"], m["epe"], m["pvband"], scales)

    def rank(m):
        violation = max(0.0, m["pvband"] - cap) / max(1.0, strict)
        return (
            violation > 0,
            candidate_score(m) + 100 * violation + 1000 * violation**2,
        )

    start = (
        env.mask,
        initial,
        env.outputs,
        local_metrics(env, env.outputs, initial, tiles),
    )
    cache = {binary_mask_key(env.mask): (initial, start[3])}
    winner = guarded = start
    selected = start if initial["pvband"] <= output_pv_ratio * strict else None
    history = []
    calls = 0

    def evaluate(candidate, kind, predicted=None):
        nonlocal calls, winner, guarded, selected
        key = binary_mask_key(candidate)
        outputs = None
        hit = key in cache
        if hit:
            m, parts = cache[key]
        else:
            if calls == limit:
                return None
            m, outputs = env.measure(candidate)
            calls += 1
            parts = local_metrics(env, outputs, m, tiles)
            cache[key] = (m, parts)
        if rank(m) < rank(winner[1]):
            assert outputs is not None
            winner = (candidate, m, outputs, parts)
        if all(m[k] <= initial[k] for k in KEYS) and candidate_score(
            m
        ) < candidate_score(guarded[1]):
            assert outputs is not None
            guarded = (candidate, m, outputs, parts)
        if m["pvband"] <= output_pv_ratio * strict and (
            selected is None or candidate_score(m) < candidate_score(selected[1])
        ):
            assert outputs is not None
            selected = (candidate, m, outputs, parts)
        env.steps += 1
        history.append(
            dict(
                kind=kind,
                block=block,
                generation=gen,
                metrics=m,
                predicted=predicted,
                cache_hit=hit,
            )
        )
        return key, m, parts

    active = [i for i in range(12) if i not in disabled]
    for block in range(blocks):
        env.commit(*winner[:3])
        env.features()
        mu, std = np.zeros(12), np.full(12, 2.0)
        bestcoef, best_param_rank = np.zeros(12), rank(winner[1])
        for gen in range(4):
            coefs = np.clip(rng.normal(mu, std, (16, 12)), -8, 8)[:field_slots]
            coefs[0] = bestcoef
            if gen == 0:
                coefs[1 : 1 + len(active)] = 2 * np.eye(12)[active]
            coefs[:, disabled] = 0
            donors = [(s[0], s[3]) for s in (winner, guarded, start)]
            keys, ranks = [], []
            for coef in coefs:
                candidate = env.candidate(coef)
                item = evaluate(candidate, "field")
                if item is None:
                    break
                key, m, parts = item
                keys.append(key)
                ranks.append(rank(m))
                donors.append((candidate, parts))
                if ranks[-1] < best_param_rank:
                    best_param_rank, bestcoef = ranks[-1], coef.copy()
            if len(keys) != len(coefs):
                break
            slots = (
                [] if mode == "field" else [(mode + "_1", strict), (mode + "_2", cap)]
            )
            for name, bound in slots:
                if mode == "strict":
                    bound = strict
                if mode == "loose":
                    bound = cap
                candidate, prediction = combine(
                    donors,
                    bound,
                    scales,
                    mode,
                    regional_rng,
                    tiles,
                    0.1 / scales["pvband"]
                    if mode == "fixed_price" and name.endswith("_2")
                    else 0.0,
                )
                if evaluate(candidate, name, prediction) is None:
                    break
            order = sorted(range(len(keys)), key=lambda i: ranks[i])
            elite = coefs[diverse_elite_indices(order, ranks, keys)]
            mu = 0.3 * mu + 0.7 * elite.mean(0)
            std = np.clip(0.3 * std + 0.7 * elite.std(0), 0.15, 4.0)
            if calls == limit:
                break
        if calls == limit:
            break
    assert len(history) <= 64 * blocks and calls <= limit and env.forwards == 1 + calls
    from .optics import NativeLithography

    oracle = NativeLithography()
    if output_pv_ratio == 1.0:
        selected = guarded
    if selected is None:
        raise RuntimeError("No feasible mask under the requested PV cap")
    final = oracle.metrics(selected[0], env.target, env.sites)
    assert final == selected[1] and final["pvband"] <= output_pv_ratio * strict
    return dict(
        mask=selected[0],
        metrics=final,
        proposals=len(history),
        candidate_forwards=calls,
        total_three_condition_forwards=calls + 2,
        history=history,
    )
