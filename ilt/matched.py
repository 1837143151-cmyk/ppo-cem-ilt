"""Selection under a shared budget of uncached candidate evaluations."""


def prefix(initial, history, budget, scales):
    from .cem import score

    def cost(m):
        return score(m["l2"], m["epe"], m["pvband"], scales)

    best = initial
    calls = 0
    for row in history:
        if calls == budget:
            break
        if row["cache_hit"]:
            continue
        calls += 1
        m = row["metrics"]
        if 40 * m["pvband"] <= 41 * initial["pvband"] and cost(m) < cost(best):
            best = m
    if calls != budget:
        raise ValueError("Requested prefix exceeds uncached trajectory length")
    return best


def matched(runs, initial, scales):
    common = min(run["candidate_forwards"] for run in runs.values())
    return dict(
        common=common,
        arms={
            name: dict(
                calls=r["candidate_forwards"],
                metrics=prefix(initial, r["history"], common, scales),
            )
            for name, r in runs.items()
        },
    )
