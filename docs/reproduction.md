# Reproduction details

Run commands from the repository root after following the [installation instructions](../README.md). The inference driver uses the first visible CUDA device. Use `CUDA_VISIBLE_DEVICES` to select a device. The training driver requires two visible GPUs. Each command runs in its own process because the LithoBench kernel loader resolves paths relative to its checkout.

## Which results can I reproduce?

| Manuscript item | Entry point or archive | Scope |
|---|---|---|
| Table I | `ilt/fields.py` | Twelve response fields in order |
| Table II | `python -m ilt.run --check` | PPO selection and CEM refinement on all ten ICCAD-13 M1 layouts |
| Table III | `reference/timing.json` | Training duration and per-layout timings of the original runs |
| Table IV | Manuscript references | Published comparison values from the cited papers |
| Table V | `continued` and `target` below | Paired online budgets |
| Table VI | `basis` and `fields` | DCT comparison and five response-group ablations |
| Table VII | `regional` and `heldout` | Regional search variants and held-out pairs |
| Table VIII | `reference/openilt_budget_points.csv` | Recorded time and quality points for SimpleILT and PPO–CEM |
| Table IX | `reference/frozen_rlilt_dqn_cem_iccad13.csv` | Native and refined DQN results. The intermediate grid-mapping row and the DQN model are outside this archive. |
| Sensitivity analysis | `tiles.csv`, `window.csv`, `sraf.csv` in `reference/` | Per-layout records. Other window and SRAF models are separate experiments. |

The paper policy uses near-field OPC only. Training and simulation for external baselines, the original timing harness and figure generation are outside this release. `tools/verify.py` recomputes selected means from saved records. A successful archive check alone does not establish a fresh GPU reproduction.

## Main protocol

The PPO rollout starts with one simulation. Greedy edits end after 60 steps without improvement or at step 500. The selected safe mask can precede the last state. PPO uses its own fixed selection coefficients and EPE proxy. CEM uses the benchmark EPE count.

Each CEM block refreshes the physical fields. Four blocks of four generations each allow 256 proposals. The main variant uses 14 field candidates and two donor recombinations per generation. Four diverse field elites update the distribution. The local donor estimates are used only for proposals. The full simulation provides the selection metrics.

The search PV reference is the PPO mask's PV Band. The search cap is 105% of that reference and the final output cap is 102.5%. The CEM objective is

```text
L2 / s_L + EPE / s_E + 0.1 * PV_Band / s_V
```

The exact scales in `reference/paper.json` are 19061.3515625, 2.8515625 and 29203.4375. The same file fixes the seeds and maximum new candidate counts from a prior field-only pass. A packed binary mask cache avoids duplicate simulation. On average 215.4 proposals require new simulation. Including the initial CEM simulation and final independent check gives 217.4 CEM calls and 547.9 total calls per layout.

The driver independently measures the PPO mask to initialize the audit record. This diagnostic, model loading, warm-up and file writes are excluded from protocol counts. The times in `metrics.json` are measurements from the current execution. Table III and the paired timing experiment in Table VIII use different timing protocols.

`reference/paper.json` stores SHA-256 digests of contiguous row-major bytes with pixel values 0 and 1. Targets and PPO masks are 2048 × 2048. CEM digests use the 1024 × 1024 editing grid. PNG files encode foreground as 255. The SHA-256 of the separate `ppo_opc.pt` file is

```text
242c3c3c70ca17b677d67f9700da614063813bfac10ccca78c5d0521684787db
```

## Training

Obtain [MetalSet through LithoBench](https://github.com/shelljane/lithobench/tree/9c74e82218e377eaf6d02d113fc1ce6e36c92aa6#download-the-dataset). The expected directory under `LITHOBENCH_ROOT` is `work/MetalSet/` with matching `glp/*.glp`, `target/*.png` and `pixelILT/*.png` files. The loader aligns all three by base name. PPO uses the target and ignores the returned reference mask. The dataset loader applies random shifts and flips to training samples.

Use a fresh output directory for each invocation. The first command below checks the distributed optimizer on synthetic data. The second performs one complete update with MetalSet. The third trains from scratch.

```bash
torchrun --standalone --nproc_per_node=2 --module ilt.train --verify --out runs/distributed
torchrun --standalone --nproc_per_node=2 --module ilt.train --smoke --out runs/smoke
torchrun --standalone --nproc_per_node=2 --module ilt.train --out runs/train
```

The default seed is 20261017. Two physical Gloo ranks maintain four virtual rollout streams. Each update collects 4 × 500 transitions, uses two PPO passes and performs 16 Adam steps. Training runs for 25 updates per epoch and 50 epochs, totaling 2.5 million environment steps. Validation on 20 targets selects the best policy. The training entry point writes `ppo_opc.pt` and local training snapshots. Use only the tensor-only policy with the inference driver.

For a newly trained policy, generate its calibration and evaluate it independently. The same reference budgets remain in effect. A new training run may produce different masks.

```bash
python -m ilt.calibrate --weights runs/train/ppo_opc.pt --out runs/calibration
python -m ilt.run --weights runs/train/ppo_opc.pt --scales runs/calibration/scales.json --out runs/retrained
```

## MetalSet splits and repeated images

LithoBench sorts aligned examples by base name. Of 16,472 indices, the first 14,825 form the training pool. The next 20 are used for checkpoint selection. After reserving the 16 records listed in `reference/heldout.json`, 1,611 remain eligible for calibration. The 128 entries in `reference/calibration.json` were sampled without replacement by **index**, with seed 20261125. Each record contributes once to the reported means.

Dataset indices are distinct across these subsets. The source dataset contains repeated target images under different names. The 128 calibration records have 127 distinct file hashes. `cell9186` and `cell9367` share one raster. Of the 128 records, 27 have a byte-identical source PNG somewhere in the training pool and 14 match a file at an index in the 50-epoch sampling schedule. This comparison is before random augmentation. The 16 held-out files are distinct by hash and have no matching PNG in the training pool, checkpoint selection or calibration records. File hashes do not detect geometrically similar layouts or differently encoded copies.

```bash
python tools/audit_split.py
python -m ilt.calibrate --smoke --check
python -m ilt.calibrate --check
```

These calibration commands use the paper policy in `weights/ppo_opc.pt`. The smoke test checks the first record only. The full command checks all 128 recorded outcomes and the resulting scales.

## Matched comparisons

```bash
python -m ilt.experiments continued --check
python -m ilt.experiments target --check
python -m ilt.experiments basis --check
python -m ilt.experiments fields --check
python -m ilt.experiments regional --check
python -m ilt.experiments heldout --check
```

Append `--layouts 1` to test one layout, or `--weights PATH` to supply the policy elsewhere. The default output is `runs/comparisons/<group>/`. In the held-out group, positions follow the manifest order. Both seeds run for each layout.

- Continued PPO resumes from the terminal state and retains the best original mask. It evaluates the original and CEM selection rules on the same continuation.
- Target-initialized CEM takes the target mask, the stored PPO PV reference and the per-layout total call budget. It runs without a policy. Add `--extra-seeds` for the two supplemental offsets. `reference/ppo_initialization_per_layout.csv` documents the separate comparison matching CEM calls alone.
- Matched-prefix results use the smallest count of new candidate simulations across variants on each layout or layout–seed pair. Cache hits consume no calls. Each arm reselects its lowest-cost feasible result within that prefix, including the initial mask. The prefix can differ across comparison groups, so a full-method row can differ from Table II.
- In `reference/metalset.csv`, `pure` denotes fields only and `recomb` denotes the two-cap method. Use the `_matched_` columns for Table VII(b). Average over seeds within layout, then over layouts.
