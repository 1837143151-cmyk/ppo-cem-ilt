"""Audit dataset IDs and byte-identical PNGs without modifying the corpus."""

import hashlib
import os
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ilt.runtime import ROOT, read


def main():
    base = (
        Path(os.getenv("LITHOBENCH_ROOT", ROOT / "external/lithobench"))
        / "work/MetalSet"
    )
    names = sorted(
        set.intersection(
            *[
                {p.stem for p in (base / k).glob(ext)}
                for k, ext in [
                    ("glp", "*.glp"),
                    ("target", "*.png"),
                    ("pixelILT", "*.png"),
                ]
            ]
        )
    )
    if len(names) != 16472:
        raise ValueError(f"Expected 16472 aligned MetalSet examples under {base}")
    manifest = read("calibration.json")
    cal = manifest["cases"]
    held = read("heldout.json")
    pool = sorted(set(range(14845, 16472)) - {c["index"] for c in held})
    if sorted(random.Random(manifest["seed"]).sample(pool, 128)) != [
        c["index"] for c in cal
    ]:
        raise ValueError("Calibration index sampling mismatch")

    def sha(i):
        return hashlib.sha256(
            (base / "target" / (names[i] + ".png")).read_bytes()
        ).hexdigest()

    for c in cal + held:
        i = c["index"]
        if names[i] != c["layout"] or sha(i) != c["file_sha256"]:
            raise ValueError(f"Unexpected target at {i}")
    # Each of four DistributedSampler streams takes 25 entries per epoch.
    sampled = set()
    for epoch in range(50):
        sampled.update(
            torch.randperm(14825, generator=torch.Generator().manual_seed(epoch))[
                :100
            ].tolist()
        )
    train = [sha(i) for i in range(14825)]
    for name, cases in [("calibration", cal), ("held-out", held)]:
        hashes = [c["file_sha256"] for c in cases]
        print(name, len(cases), "indices,", len(set(hashes)), "distinct target files")
        for label, ids in [
            ("training pool", range(14825)),
            ("sampled indices", sampled),
            ("selection", range(14825, 14845)),
        ]:
            seen = {train[i] if i < 14825 else sha(i) for i in ids}
            matches = [c["layout"] for c in cases if c["file_sha256"] in seen]
            print(label, len(matches), matches)
    print("Sampled training indices before augmentation", len(sampled))


if __name__ == "__main__":
    main()
