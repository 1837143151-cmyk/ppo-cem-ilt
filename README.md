# PPO–CEM for inverse lithography

Research code for **Two-Stage Inverse Lithography Optimization With PPO and CEM Using Forward Simulation Feedback** by Aoxue Tao, Feiyang Dai, and Sihai Zhang.

A frozen PPO policy edits a binary mask on a 256 × 256 grid. The cross-entropy method (CEM) then searches over twelve boundary displacement fields and recombines regional candidates on a 1024 × 1024 grid. Both stages use forward lithography simulation. Final metrics use the 2048 × 2048 benchmark grid.

## ICCAD-13 results

The table gives arithmetic means over the ten M1 layouts. One simulation call covers nominal exposure and both process corners.

| Output | Squared L2 | EPE count | PV Band | Cumulative calls |
|---|---:|---:|---:|---:|
| PPO | 39,854.6 | 12.4 | 52,068.6 | 330.5 |
| PPO + CEM | 32,309.2 | 2.9 | 51,817.4 | 547.9 |

Check the recorded results with standard Python from the repository root. This command reads the reference files without running a simulator.

```bash
python tools/verify.py
```

## Set up the simulator

The tested environment uses Linux, Python 3.8.19, PyTorch 2.2.1 with CUDA 12.1 and an RTX 3090. Use a clean Python environment and a compatible NVIDIA driver. The commands below pin the [LithoBench source](https://github.com/shelljane/lithobench/tree/9c74e82218e377eaf6d02d113fc1ce6e36c92aa6) used for the reproduction check.

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
git clone https://github.com/shelljane/lithobench.git external/lithobench
git -C external/lithobench checkout 9c74e82218e377eaf6d02d113fc1ce6e36c92aa6
export LITHOBENCH_ROOT="$PWD/external/lithobench"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests
```

Use a trusted checkout. The simulator loads its optical kernels locally. The pinned source includes the ICCAD-13 GLP inputs and the kernels required for inference. MetalSet is needed for training, calibration and the held-out comparison only. Run commands without Python optimization flags so the protocol assertions remain active.

## Reproduce the main result

The policy is a separate tensor-only PyTorch state dictionary named `ppo_opc.pt`. Place the authors' checkpoint in `weights/` or supply its path with `--weights`. The source tree excludes checkpoint binaries. If the checkpoint is unavailable, follow the [training instructions](docs/reproduction.md#training) to train a new policy.

```bash
python tools/verify.py --weights weights/ppo_opc.pt
python -m ilt.run --layouts 1 --out runs/example --check
python -m ilt.run --out runs/main --check
python tools/verify.py --run runs/main
```

The expected final values for layout 1 are **45,643 squared L2, 2 EPE violations, 59,610 PV Band and 505 calls**. Each layout folder contains `metrics.json`, `trajectory.json`, the PPO mask at 2048, and the refined mask at 1024 and 2048. The final command reopens the PNGs and checks their binary pixels against the stored digests.

`--check` compares against the paper checkpoint, seeds, call counts and exact mask hashes. Other CUDA, FFT or library versions can change decisions near a threshold. For a different checkpoint, omit `--check` and provide its calibration with `--scales`. If the CUDA runtime lacks the pip NVRTC library, `python -m ilt.run --unfused` uses the standard simulator for PPO as well.

## Repository guide

| Location | Contents |
|---|---|
| `ilt/ppo.py` and `ilt/train.py` | Environment, policy, value network and distributed training |
| `ilt/inference.py` and `ilt/fast_inference.py` | Greedy rollout, safety filter and trajectory selection |
| `ilt/fields.py` and `ilt/cem.py` | Response fields, search, caching and donor selection |
| `ilt/optics.py` and `ilt/fused_optics.py` | EPE sites, independent output evaluation and CUDA inference kernel |
| `ilt/calibrate.py` and `ilt/experiments.py` | MetalSet calibration, paired comparisons and ablations |
| `reference/` | Paper results, layout manifests and selected comparison data |
| `tools/` and `tests/` | Result verification, split audit and unit tests |

See [Reproduction details](docs/reproduction.md) for the table mapping, training recipe, split audit and scope of the comparison data. [Third-party notices](THIRD_PARTY.md) identify external code and data. Citation metadata is provided in [CITATION.cff](CITATION.cff).
