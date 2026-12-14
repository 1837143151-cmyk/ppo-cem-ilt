"""Run the Table II protocol on ICCAD-13 layouts, numbered from 1."""

import argparse
from pathlib import Path
import time
from .runtime import configure, policy, target_image, digest, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/ppo_opc.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/main"))
    parser.add_argument(
        "--layouts",
        nargs="+",
        type=int,
        choices=range(1, 11),
        default=list(range(1, 11)),
    )
    parser.add_argument(
        "--unfused",
        action="store_true",
        help="Use the standard LithoBench forward in both stages",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Require archive metrics, counts and bitwise masks",
    )
    parser.add_argument("--scales", type=Path, help="JSON output from ilt.calibrate")
    args = parser.parse_args()
    config = read("paper.json")
    if args.scales:
        import json, math

        data = json.loads(args.scales.read_text())["scales"]
        if not all(math.isfinite(data[k]) and data[k] > 0 for k in config["scales"]):
            parser.error("Calibration scales must be finite and positive")
        config["scales"] = data
    out = args.out.resolve()
    weights = args.weights.resolve()
    if not weights.is_file():
        parser.error("Provide the tensor-only policy via --weights")
    configure()
    import cv2
    import torch
    from .optics import OfficialSites, NativeLithography
    from .fields import Environment
    from .inference import run_one
    from .cem import refine_ppo

    model = policy(weights, not args.unfused)
    oracle = NativeLithography()
    env = Environment(torch.device("cuda:0"))
    run_one(
        model, target_image(args.layouts[0]), True, limit=10, legacy_diagnostics=False
    )
    for i in args.layouts:
        record = config["layouts"][i - 1]
        target = target_image(i)
        if digest(target) != record["target_sha256"]:
            raise ValueError(
                f"Layout {i}: wrong ICCAD target, check GLP files and rasterization."
            )
        result = run_one(model, target, True, legacy_diagnostics=False)
        mask = result["best"]
        initial = oracle.metrics(mask, target, OfficialSites(target))
        calls = 1 + len(result["trace"])
        torch.cuda.synchronize()
        start = time.perf_counter()
        refinement = refine_ppo(
            env,
            target,
            mask,
            initial,
            record["seed"],
            record["budget"],
            config["scales"],
            mode="balanced",
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        final = refinement.pop("mask")
        history = refinement.pop("history")
        report = dict(
            scales=config["scales"],
            layout=i,
            seed=record["seed"],
            budget=record["budget"],
            target_sha256=digest(target),
            ppo_sha256=digest(mask),
            cem_sha256=digest(final),
            ppo=initial,
            cem=refinement["metrics"],
            ppo_calls=calls,
            total_calls=calls + refinement["total_three_condition_forwards"],
            new_evals=refinement["candidate_forwards"],
            proposals=refinement["proposals"],
            selected_step=result["beststep"],
            ppo_seconds=result["seconds"],
            cem_seconds=seconds,
        )
        folder = out / f"M1_test{i}"
        write(folder / "metrics.json", report)
        write(folder / "trajectory.json", dict(ppo=result["trace"], cem=history))
        for k, v in [
            ("ppo_2048", mask),
            ("cem_1024", final),
            ("cem_2048", final.repeat_interleave(2, 0).repeat_interleave(2, 1)),
        ]:
            if not cv2.imwrite(
                str(folder / (k + ".png")), v.detach().cpu().byte().numpy() * 255
            ):
                raise OSError(f"Failed to write mask {k}")
        print(i, initial, report["cem"], report["total_calls"], flush=True)
        if args.check:
            from .protocol import compare

            compare(report, record)
            print(f"M1_test{i}: archive verified", flush=True)


if __name__ == "__main__":
    main()
