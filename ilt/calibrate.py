"""Compute the three CEM scales on the fixed MetalSet validation subset."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .runtime import configure, read, write, policy, digest


def metal_target(root, case):
    import cv2
    import torch

    path = root / "work/MetalSet/target" / (case["layout"] + ".png")
    if sha256(path.read_bytes()).hexdigest() != case["file_sha256"]:
        raise ValueError(f"MetalSet file differs from the paper version: {path.name}")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    image = cv2.resize(image, (2048, 2048), interpolation=cv2.INTER_NEAREST)
    return torch.from_numpy(image >= 128).float().to("cuda:0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/ppo_opc.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/calibration"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Check the first target only, without generating scales",
    )
    args = parser.parse_args()
    weights, out = args.weights.resolve(), args.out.resolve()
    root = configure()
    from .inference import run_one
    from .optics import OfficialSites, NativeLithography

    model, oracle = policy(weights), NativeLithography()
    cases = read("calibration.json")["cases"]
    paper = read("paper.json")
    rows = []
    for case in cases:
        target = metal_target(root, case)
        if digest(target) != case["target_sha256"]:
            raise ValueError("Raster mismatch")
        run = run_one(model, target, True, legacy_diagnostics=False)
        selected = oracle.metrics(run["best"], target, OfficialSites(target))
        row = dict(
            layout=case["layout"],
            selected=selected,
            steps=len(run["trace"]),
            selected_step=run["beststep"],
        )
        if args.check and any(row[k] != case[k] for k in row):
            raise ValueError(f"Calibration mismatch: {row}")
        write(out / (case["layout"] + ".json"), row)
        print(row, flush=True)
        rows.append(row)
        if args.smoke:
            return
    scales = {k: mean(row["selected"][k] for row in rows) for k in paper["scales"]}
    if args.check and scales != paper["scales"]:
        raise ValueError(f"Scale mismatch: {scales}")
    write(out / "scales.json", dict(scales=scales, n=len(rows)))
    print(scales)


if __name__ == "__main__":
    main()
