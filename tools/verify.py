"""Check the published aggregates with Python alone, or audit generated outputs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ilt.runtime import REFERENCE, read
from ilt.protocol import compare

KEYS = ("l2", "epe", "pvband")
WEIGHTS = "242c3c3c70ca17b677d67f9700da614063813bfac10ccca78c5d0521684787db"


def require(condition, description):
    if not condition:
        raise ValueError(description)


def rows(name, **filters):
    with (REFERENCE / (name + ".csv")).open(newline="") as f:
        return [
            r
            for r in csv.DictReader(f)
            if all(r[k] == str(v) for k, v in filters.items())
        ]


def summarize(name, data, expected, prefix="", pv="pvband"):
    keys = ("l2", "epe", pv)
    values = tuple(mean(float(r[prefix + k]) for r in data) for k in keys)
    require(values == expected, f"{name} mismatch: {values}")
    print(f"{name:26s} {values[0]:10.3f} {values[1]:8.4f} {values[2]:11.3f}")


def run_files(folder, record):
    import cv2
    import numpy as np

    def load(name):
        return json.loads((folder / (name + ".json")).read_text())

    compare(load("metrics"), record)
    trace = load("trajectory")
    require(len(trace["ppo"]) + 1 == record["ppo_calls"], "PPO length")
    require(len(trace["cem"]) == record["proposals"], "Proposal count")
    require(
        sum(not r["cache_hit"] for r in trace["cem"]) == record["new_evals"],
        "New candidates",
    )

    def pixels(name, n):
        image = cv2.imread(str(folder / (name + ".png")), cv2.IMREAD_UNCHANGED)
        require(
            image is not None
            and image.shape == (n, n)
            and image.dtype == np.uint8
            and np.all((image == 0) | (image == 255)),
            name,
        )
        return image // 255

    for key, size in (("ppo", 2048), ("cem", 1024)):
        image = pixels(f"{key}_{size}", size)
        require(
            hashlib.sha256(image.tobytes()).hexdigest() == record[key + "_sha256"],
            f"{folder} {key} hash",
        )
    require(
        np.array_equal(pixels("cem_2048", 2048), image.repeat(2, 0).repeat(2, 1)),
        "CEM upsampling",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        help="Check metrics, trajectories and PNGs for all ten layouts",
    )
    parser.add_argument(
        "--weights", type=Path, help="Verify file SHA-256 without deserializing"
    )
    args = parser.parse_args()
    if args.weights:
        require(
            hashlib.sha256(args.weights.read_bytes()).hexdigest() == WEIGHTS,
            "Unexpected checkpoint SHA-256",
        )
    paper = read("paper.json")
    layouts = paper["layouts"]
    cal = read("calibration.json")["cases"]
    held = read("heldout.json")
    require(
        (len(cal), len(held), len(layouts)) == (128, 16, 10), "Unexpected layout count"
    )
    # Uniform sampling is without replacement over dataset indices.
    for key in ["layout", "index"]:
        require(
            len({c[key] for c in cal + held}) == 144,
            "MetalSet overlap or duplicate: " + key,
        )
    require(
        len({r["file_sha256"] for r in cal}) == 127,
        "Expected one duplicated calibration raster",
    )
    require(
        {r["file_sha256"] for r in cal}.isdisjoint(r["file_sha256"] for r in held),
        "Calibration and held-out overlap",
    )
    require(all(14845 <= r["index"] < 16472 for r in cal + held), "Validation indices")
    require(
        {r["target_sha256"] for r in cal}.isdisjoint(
            r["target_sha256"] for r in layouts
        ),
        "Calibration overlap",
    )
    require(
        all(mean(c["selected"][k] for c in cal) == paper["scales"][k] for k in KEYS),
        "Calibration means",
    )
    timings = read("timing.json")["per_layout"]
    budgets = [231, 233, 232, 210, 220, 228, 217, 201, 224, 211]
    for i, r in enumerate(layouts, 1):
        compare(r, r)
        require(
            (r["layout"], r["seed"], r["budget"]) == (i, 20261016 + i, budgets[i - 1]),
            "Bad layout protocol",
        )
        t = timings[i - 1]
        require(
            t["layout"] == i
            and t["ppo_mask_sha256"] == r["ppo_sha256"]
            and t["total_three_condition_calls"] == r["total_calls"],
            "Timing record",
        )
        if args.run:
            run_files(args.run / f"M1_test{i}", r)
    print("Configuration                   L2       EPE     PV Band")
    summarize("PPO", [r["ppo"] for r in layouts], (39854.6, 12.4, 52068.6))
    summarize("PPO + CEM", [r["cem"] for r in layouts], (32309.2, 2.9, 51817.4))
    require(mean(r["total_calls"] for r in layouts) == 547.9, "Mean calls")
    for key, expected in [
        ("original", (39434.3, 10.9, 52263.8)),
        ("common", (39586.0, 10.7, 52118.5)),
    ]:
        summarize(
            "Continued PPO " + key,
            rows("ppo_extension_per_layout", method="continue_matched_" + key),
            expected,
        )
    summarize(
        "CEM from target",
        rows("online_equal_budget_iccad13", seed_index=0),
        (35631.2, 7.0, 48287.3),
        "target_cem_",
    )
    for key, expected in [
        ("dct12", (38949.7, 7.0, 52522.7)),
        ("physics12", (32780.5, 3.6, 51936.3)),
    ]:
        data = rows("physics_dct12_per_layout")
        require(
            mean(int(r["matched_total_cem_forwards"]) for r in data) == 222.3,
            "Basis matched calls",
        )
        summarize(key, data, expected, key + "_")
    for key, expected in [
        ("full", (32317.7, 3.0, 51685.1)),
        ("no_multi", (34285.6, 3.7, 52369.4)),
        ("no_error", (32885.4, 3.9, 51630.2)),
        ("no_epe", (32717.3, 3.7, 51940.6)),
        ("no_pv", (32375.1, 3.7, 52350.2)),
        ("no_geometry", (33092.5, 3.5, 51923.8)),
    ]:
        summarize(
            "Fields " + key,
            rows("ablations", experiment="fields", arm=key),
            expected,
            pv="pv",
        )
    for key, expected in [
        ("field", (32907.2, 3.7, 51757.9)),
        ("random", (33658.8, 3.7, 51717.5)),
        ("unpriced", (32984.2, 3.1, 51735.6)),
        ("strict", (33119.3, 3.1, 51630.3)),
        ("loose", (33198.3, 3.1, 51615.4)),
        ("fixed_price", (33250.7, 3.0, 51404.2)),
        ("full", (32386.3, 3.0, 51698.1)),
    ]:
        data = rows("ablations", experiment="regional", arm=key)
        require(
            mean(int(r["matched_forwards"]) for r in data) == 205.6,
            "ICCAD matched budget",
        )
        summarize("Regional " + key, data, expected, pv="pv")
    data = rows("metalset")
    require(
        len(data) == 32
        and {(r["layout"], int(r["seed"])) for r in data}
        == {(c["layout"], s) for c in held for s in [20261125, 20261126]},
        "Held-out pairs",
    )
    require(
        mean(int(r["paired_candidate_calls"]) for r in data) == 214.1875,
        "MetalSet matched budget",
    )
    summarize(
        "Held-out field", data, (16761.5625, 1.34375, 29770.4375), "pure_matched_"
    )
    summarize(
        "Held-out regional", data, (16147.59375, 1.1875, 29905.65625), "recomb_matched_"
    )
    data = rows("frozen_rlilt_dqn_cem_iccad13")
    summarize("Frozen DQN", data, (42932.8, 15.2, 55005.7), "frozen_dqn_")
    summarize("Frozen DQN + CEM", data, (33625.5, 7.0, 54962.2), "frozen_dqn_cem_")
    print("Reference checks passed. Mean online calls = 547.9")
    if args.run:
        print("Verified ten sets of generated masks, counts and metrics.")


if __name__ == "__main__":
    main()
