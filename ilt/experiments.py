"""Paired baselines and matched-prefix experiments for Tables V–VII."""

import argparse
import csv
from pathlib import Path
import torch
from .runtime import REFERENCE, configure, digest, policy, read, target_image, write
from .calibrate import metal_target
from .cem import refine_ppo, score
from .matched import matched

OMIT = {
    "no_multi": [1, 2, 3],
    "no_error": [4, 5],
    "no_epe": [6, 7, 8, 9],
    "no_pv": [10],
    "no_geometry": [11],
}
REGIONAL = ["field", "random", "unpriced", "strict", "loose", "fixed_price", "full"]
KEYS = ("l2", "epe", "pvband")


def reference(name, **keys):
    with (REFERENCE / (name + ".csv")).open(newline="") as stream:
        (row,) = [
            r
            for r in csv.DictReader(stream)
            if all(r[k] == str(v) for k, v in keys.items())
        ]
    return row


def check_metrics(actual, row, prefix="", ablation=False):
    for key in KEYS:
        col = prefix + ("pv" if ablation and key == "pvband" else key)
        if actual[key] != float(row[col]):
            raise ValueError(f"{col}: {actual[key]} != {row[col]}")


@torch.no_grad()
def extend(model, run, initial, record, scales, oracle, target, sites):
    """Continue from the terminal state. Keep the original best as a candidate."""
    from .inference import advance, decide

    def value(m):
        return score(*(m[k] for k in KEYS), scales)

    stop = len(run["trace"])
    common, mask = initial, run["best"].clone()
    for step in range(stop + 1, stop + record["new_evals"] + 2):
        advance(model, run, decide(model, run, True), step)
        inside, outside = sites.values(model.env.printed_contour)
        info = run["trace"][-1]["info"]
        row = dict(
            l2=info["loss"],
            pvband=info["pvband"],
            epe=float((inside < 0.5).sum() + (outside >= 0.5).sum()),
        )
        if row["pvband"] <= 1.025 * initial["pvband"] and value(row) < value(common):
            common, mask = row, model.env.img_mask.clone()
    verified = oracle.metrics(mask, target, sites)
    assert all(verified[k] == common[k] for k in KEYS)
    assert len(run["trace"]) + 2 == record["total_calls"]
    return dict(original=oracle.metrics(run["best"], target, sites), common=verified)


def check_group(group, report, layout, seed):
    for name, arm in report["arms"].items():
        if group == "heldout":
            row = reference("metalset", layout=layout, seed=seed)
            assert report["common"] == int(row["paired_candidate_calls"])
            assert arm["calls"] == int(row[name + "_candidate_calls"])
            check_metrics(arm["metrics"], row, name + "_matched_")
        elif group == "basis":
            row = reference("physics_dct12_per_layout", layout=layout)
            assert report["common"] == int(row["matched_candidate_forwards"])
            check_metrics(arm["metrics"], row, name + "_")
        else:
            row = reference("ablations", experiment=group, arm=name, layout=layout)
            assert report["common"] == int(row["matched_forwards"])
            assert arm["calls"] == int(row["forwards"])
            check_metrics(arm["metrics"], row, ablation=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group",
        choices=["continued", "target", "basis", "fields", "regional", "heldout"],
    )
    parser.add_argument("--weights", type=Path, default=Path("weights/ppo_opc.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/comparisons"))
    parser.add_argument(
        "--layouts",
        nargs="+",
        type=int,
        help="One-based positions within this benchmark",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--extra-seeds",
        action="store_true",
        help="Also use offsets 1000 and 2000 for target CEM",
    )
    args = parser.parse_args()
    group = args.group
    paper = read("paper.json")
    scales = paper["scales"]
    metal = group == "heldout"
    cases = read("heldout.json") if metal else paper["layouts"]
    indices = args.layouts or range(1, len(cases) + 1)
    if any(i < 1 or i > len(cases) for i in indices):
        parser.error("Layout outside the selected benchmark")
    out = args.out.resolve() / group
    weights = args.weights.resolve()
    root = configure()
    from .fields import Environment
    from .inference import run_one
    from .optics import NativeLithography, OfficialSites

    model = None if group == "target" else policy(weights)
    oracle = NativeLithography()
    env = Environment(torch.device("cuda:0"))
    if group == "basis":
        dct = Environment(env.device, dct=True)
    for i in indices:
        record = cases[i - 1]
        layout = record["layout"]
        folder = out / (layout if metal else f"M1_test{i}")
        target = metal_target(root, record) if metal else target_image(i)
        if not metal and digest(target) != record["target_sha256"]:
            raise ValueError(f"Wrong target: {i}")
        sites = OfficialSites(target)
        if group == "target":
            start = oracle.metrics(target[::2, ::2], target, sites)
            for j in range(3 if args.extra_seeds else 1):
                seed = record["seed"] + 1000 * j
                result = refine_ppo(
                    env,
                    target,
                    target,
                    start,
                    seed,
                    record["total_calls"] - 2,
                    scales,
                    "balanced",
                    reference_pv=record["ppo"]["pvband"],
                    blocks=32,
                )
                assert result["total_three_condition_forwards"] == record["total_calls"]
                if args.check:
                    row = reference(
                        "online_equal_budget_iccad13", layout=i, seed_index=j
                    )
                    check_metrics(result["metrics"], row, "target_cem_")
                write(
                    folder / f"{seed}.json",
                    dict(
                        seed=seed,
                        metrics=result["metrics"],
                        calls=record["total_calls"],
                    ),
                )
                print(layout, seed, result["metrics"], flush=True)
            continue
        run = run_one(model, target, True, legacy_diagnostics=False)
        mask = run["best"]
        initial = oracle.metrics(mask, target, sites)
        if not metal:
            if (
                digest(mask) != record["ppo_sha256"]
                or len(run["trace"]) + 1 != record["ppo_calls"]
            ):
                raise ValueError(
                    "The matched comparisons require the paper policy and trajectory"
                )
        if group == "continued":
            result = extend(model, run, initial, record, scales, oracle, target, sites)
            if args.check:
                for name, metrics in result.items():
                    check_metrics(
                        metrics,
                        reference(
                            "ppo_extension_per_layout",
                            layout=i,
                            method="continue_matched_" + name,
                        ),
                    )
            write(folder / "continued.json", result)
            print(layout, result, flush=True)
            continue
        for seed in [20261125, 20261126] if metal else [record["seed"]]:

            def search(mode="balanced", disabled=(), engine=env):
                return refine_ppo(
                    engine,
                    target,
                    mask,
                    initial,
                    seed,
                    256 if metal else record["budget"],
                    scales,
                    mode,
                    disabled=disabled,
                )

            if group == "basis":
                runs = {
                    "physics12": search("field"),
                    "dct12": search("field", engine=dct),
                }
            elif group == "fields":
                runs = {
                    "full": search(),
                    **{name: search(disabled=idx) for name, idx in OMIT.items()},
                }
            elif group == "regional":
                runs = {
                    name: search("balanced" if name == "full" else name)
                    for name in REGIONAL
                }
            else:
                runs = {"pure": search("field"), "recomb": search()}
            report = matched(runs, initial, scales)
            if args.check:
                if metal:
                    row = reference("metalset", layout=layout, seed=seed)
                    check_metrics(initial, row, "ppo_")
                    assert int(row["ppo_calls"]) == len(run["trace"]) + 1
                check_group(group, report, layout, seed)
            write(
                folder / f"{seed}.json",
                dict(layout=layout, seed=seed, initial=initial, **report),
            )
            for name, result in runs.items():
                write(folder / f"{seed}_{name}.json", result["history"])
            print(
                layout,
                seed,
                report["common"],
                "verified" if args.check else "done",
                flush=True,
            )


if __name__ == "__main__":
    main()
