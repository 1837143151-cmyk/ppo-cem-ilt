"""Bootstrap LithoBench before importing its device-dependent modules."""

import os
from pathlib import Path
import sys
import hashlib
import json

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "reference"


def configure(training=False):
    if not __debug__:
        raise RuntimeError("Run without -O so protocol checks stay enabled.")
    root = (
        Path(os.getenv("LITHOBENCH_ROOT", ROOT / "external" / "lithobench"))
        .expanduser()
        .resolve()
    )
    if not (root / "config/lithosimple.txt").is_file():
        raise FileNotFoundError(
            "Set LITHOBENCH_ROOT to your trusted LithoBench checkout."
        )
    if not training and "LOCAL_RANK" in os.environ:
        raise RuntimeError("Run inference with python, not torchrun.")
    import torch
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA GPU is required. For CPU result checks use python tools/verify.py."
        )
    os.environ["PPO_DEVICE"] = "cuda:0"
    sys.path.insert(0, str(root / "thirdparty" / "adaptive-boxes"))
    sys.path.insert(0, str(root))
    # The reference simulator resolves its kernel directory relative to cwd.
    os.chdir(root)
    import pycommon.settings as settings

    settings.DEVICE = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
    return root


def read(name):
    return json.loads((REFERENCE / name).read_text(encoding="utf8"))


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def digest(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().byte().contiguous().numpy().tobytes()
    ).hexdigest()


def target_image(index):
    import torch
    from pycommon.glp import Design

    g = Design(f"benchmark/ICCAD2013/M1_test{index}.glp", down=1)
    g.center(2048, 2048, 384, 384)
    return torch.as_tensor(
        g.mat(2048, 2048, 384, 384), dtype=torch.float32, device="cuda:0"
    )


def policy(weights, fused=True):
    import torch
    from . import ppo, fast_inference

    model = ppo.RLILT()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.policy.load_state_dict(state, strict=True)
    model.policy.eval()
    fast_inference.install(model, ppo, opc=True)
    if fused:
        from .fused_optics import install

        install(model.env.litho)
    return model
