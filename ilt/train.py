"""Two physical DDP ranks, four virtual rollout ranks, original four-rank PPO batches."""

import argparse
import copy
import hashlib
import json
import os
import random
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data.distributed import DistributedSampler

from .runtime import configure

SOURCE = Path(__file__).with_name("ppo.py")


def write(path, obj):
    temp = path.with_name("." + path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def get_rng():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
    )


def set_rng(r):
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])
    torch.set_rng_state(r["torch"])
    torch.cuda.set_rng_state(r["cuda"])


def new_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    return get_rng()


def gae_targets(reward, value, next_value, terminated, truncated, gamma, lam):
    advantage = torch.zeros_like(reward)
    g = torch.zeros((), device=reward.device)
    for t in reversed(range(len(reward))):
        if terminated[t] or truncated[t]:
            g = torch.zeros((), device=reward.device)
        delta = reward[t] + gamma * (0.0 if terminated[t] else next_value[t]) - value[t]
        g = delta + gamma * lam * g
        advantage[t] = g
    returns = advantage + value
    return (advantage - advantage.mean()) / (advantage.std() + 1e-8), returns, advantage


@torch.no_grad()
def prepare(model, buffer, ppo):
    n = len(buffer.rewards)
    assert n == 500
    values = torch.tensor(buffer.values, dtype=torch.float32, device=ppo.DEVICE)
    next_v = torch.zeros_like(values)
    next_v[:-1] = values[1:]
    for index, obs in buffer.next_states.items():
        next_v[index] = model.policy.get_value(
            obs.unsqueeze(0).to(ppo.DEVICE).float()
        ).item()
    rewards = torch.tensor(buffer.rewards, dtype=torch.float32, device=ppo.DEVICE)
    terminal = torch.tensor(buffer.terminated, device=ppo.DEVICE)
    trunc = torch.tensor(buffer.truncated, device=ppo.DEVICE)
    assert not terminal.any() and int(trunc.sum()) == 1 and trunc[-1]
    adv, ret, raw = gae_targets(
        rewards, values, next_v, terminal, trunc, ppo.GAMMA, ppo.GAE_LAMBDA
    )
    return dict(
        states=torch.stack(buffer.states),
        masks=torch.stack(buffer.action_masks),
        actions=torch.tensor(buffer.actions, dtype=torch.long, device=ppo.DEVICE),
        logp=torch.tensor(buffer.logprobs, dtype=torch.float32, device=ppo.DEVICE),
        advantage=adv,
        returns=ret,
        diagnostic=dict(
            adv_mean=float(raw.mean()),
            adv_std=float(raw.std()),
            val_mean=float(values.mean()),
        ),
    )


def ppo_loss(network, shard, indices, ppo):
    logp, value, entropy = network(
        shard["states"][indices].to(ppo.DEVICE).float(),
        action_masks=shard["masks"][indices].to(ppo.DEVICE),
        actions=shard["actions"][indices],
    )
    ratios = torch.exp(logp - shard["logp"][indices])
    adv = shard["advantage"][indices]
    policy = -torch.minimum(
        ratios * adv, ratios.clamp(1.0 - ppo.CLIP_PARAM, 1.0 + ppo.CLIP_PARAM) * adv
    ).mean()
    vf = F.mse_loss(value, shard["returns"][indices])
    ent = entropy.mean()
    return policy + ppo.VF_COEF * vf - ppo.ENTROPY_COEF * ent, (policy, vf, ent)


def update(model, shards, rngs, ppo):
    """Accumulate two virtual microbatches before each synchronized Adam step."""
    assert len(shards) == 2 and ppo.BATCH_SIZE == 64 and ppo.PPO_EPOCHS == 2
    n = len(shards[0]["actions"])
    assert n == 500 and len(shards[1]["actions"]) == n
    stats = np.zeros(3)
    steps = 0
    for _ in range(ppo.PPO_EPOCHS):
        orders = []
        for j in range(2):
            set_rng(rngs[j])
            orders.append(torch.randperm(n))
            rngs[j] = get_rng()
        for start in range(0, n, ppo.BATCH_SIZE):
            model.optimizer.zero_grad()
            for j in range(2):
                # DDP averages physical ranks; /2 additionally averages virtual ranks.
                context = model.policy_ddp.no_sync() if j == 0 else nullcontext()
                with context:
                    loss, parts = ppo_loss(
                        model.policy_ddp, shards[j], orders[j][start : start + 64], ppo
                    )
                    (loss * 0.5).backward()
                stats += np.asarray([float(p.detach()) for p in parts]) * 0.5
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 0.5)
            model.optimizer.step()
            steps += 1
    assert steps == 16
    return dict(
        optimizer_steps=steps,
        p_loss=float(stats[0] / steps),
        v_loss=float(stats[1] / steps),
        entropy=float(stats[2] / steps),
        local_rollout_transitions=1000,
        global_rollout_transitions=2000,
        effective_global_minibatches=[256] * 7 + [208],
        ppo_epochs=2,
        advantage_normalization="separate for each virtual rank, 500 transitions",
        virtual_diagnostics=[s["diagnostic"] for s in shards],
    )


def sync_scales(envs):
    for name in ("l2", "epe", "pv", "sidelobe"):
        scales = [e.reward_scales()[name] for e in envs]
        total = torch.zeros(3, dtype=torch.float64, device=envs[0].mask.device)
        for scale in scales:
            if scale.mean is not None:
                total += total.new_tensor([scale.mean, scale.var + scale.mean**2, 1.0])
        dist.all_reduce(total)
        if total[2] > 0:
            mean = float(total[0] / total[2])
            variance = max(float(total[1] / total[2]) - mean**2, 0.0)
            for scale in scales:
                scale.mean = mean
                scale.var = variance


def save_checkpoint(model, envs, rngs, epoch, history, ppo):
    payload = dict(
        virtual_ranks=[ppo.RANK, ppo.RANK + 2],
        rng=rngs,
        reward_scales=[
            {k: s.state_dict() for k, s in e.reward_scales().items()} for e in envs
        ],
    )
    ranks = [None] * 2
    dist.all_gather_object(ranks, payload)
    if ppo.RANK == 0:
        model.env = envs[0]
        tmp = ROOT / ".checkpoint.tmp"
        model.save(str(tmp))
        c = torch.load(tmp, map_location="cpu")
        c.update(
            virtual_rank_state=ranks,
            virtual_world_size=4,
            physical_world_size=2,
            global_environment_steps=model.global_step * 4,
            total_ppo_updates=model.current_epoch * 25,
            dual_resume_source_sha256=hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
        )
        torch.save(c, tmp)
        os.replace(tmp, ROOT / f"train_epoch{epoch}.pth")
        if history["val_cost"][-1] < model.best_loss:
            model.best_loss = history["val_cost"][-1]
            model.best_sel_cost = model.best_loss
            c.update(best_loss=model.best_loss, best_sel_cost=model.best_sel_cost)
            tmp = ROOT / ".best.tmp"
            torch.save(
                {k: v.detach().cpu() for k, v in model.policy.state_dict().items()}, tmp
            )
            os.replace(tmp, ROOT / "ppo_opc.pt")
            # Latest resume checkpoint must retain the newly improved selection state.
            tmp = ROOT / ".latest.tmp"
            torch.save(c, tmp)
            os.replace(tmp, ROOT / f"train_epoch{epoch}.pth")
        np.save(ROOT / "metrics_history.npy", history)

    values = torch.tensor([model.best_loss, model.best_sel_cost], device=ppo.DEVICE)
    dist.broadcast(values, 0)
    model.best_loss = float(values[0])
    model.best_sel_cost = float(values[1])
    dist.barrier()


def validation(model, env, targets, ppo):
    model.env = env
    if ppo.RANK == 0:
        model.policy.eval()
        rows = []
        for target in targets:
            mask, l2, epe, pv, cost = model.run(target, info_require=True)
            ein, eout = model.epe_checker.run(mask.clone(), env.img_target)
            rows.append([l2, epe, pv, cost, float(ein + eout)])
        result = torch.tensor(
            np.mean(rows, axis=0), dtype=torch.float32, device=ppo.DEVICE
        )
    else:
        result = torch.zeros(5, device=ppo.DEVICE)
    dist.broadcast(result, 0)
    return result.cpu().tolist()


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--end-epoch", type=int, default=50)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Validate distributed updates without the dataset",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Stop after one full PPO update on MetalSet",
    )
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "0")) != 2:
        parser.error("Launch with torchrun --nproc_per_node=2")
    ROOT = args.out.resolve()
    ROOT.mkdir(parents=True, exist_ok=True)
    configure(training=True)
    from . import ppo

    assert ppo.DDP_ENABLED and ppo.WORLD_SIZE == 2
    assert ppo.EPISODE == 100 and ppo.VAL_EPISODE == 20 and ppo.MAX_TIMESTEP == 500
    if args.verify:
        verify(ppo)
        dist.destroy_process_group()
        return
    model = ppo.RLILT(size=ppo.FULL_SIZE)
    assert not any(
        isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.Dropout))
        for m in model.policy.modules()
    )
    start = model.current_epoch
    assert 0 <= start < args.end_epoch <= 50
    primary = model.env
    secondary = ppo.ILTEnv(primary.img_target.clone(), ppo.KERNEL_SIZE)
    for name, scale in primary.reward_scales().items():
        secondary.reward_scales()[name].load_state_dict(scale.state_dict())
    envs = [primary, secondary]
    buffers = [ppo.RolloutBuffer(), ppo.RolloutBuffer()]
    virtual = [ppo.RANK, ppo.RANK + 2]
    rngs = [new_rng(ppo.PPO_SEED + v) for v in virtual]
    from lithobench.dataset import loadersILT

    train_loader, val_loader = loadersILT("MetalSet", ppo.FULL_SIZE, 1, 0)
    dataset = train_loader.dataset
    if (len(dataset), len(val_loader.dataset)) != (14825, 1647):
        raise ValueError(
            "Expected the complete MetalSet split (14825 training, 1647 validation)"
        )
    samplers = [
        DistributedSampler(dataset, num_replicas=4, rank=v, shuffle=True)
        for v in virtual
    ]
    targets = []
    if ppo.RANK == 0:
        for i, (target, _) in enumerate(val_loader):
            if i >= 20:
                break
            targets.append(target.squeeze().to(ppo.DEVICE))
    if ppo.RANK == 0:
        assert len(targets) == 20
    if ppo.RANK == 0:
        assert not (ROOT / "manifest.json").exists(), "Choose a fresh output directory."
        history = {
            k: []
            for k in (
                "train_l2",
                "train_epe_proxy",
                "train_pvband",
                "train_reward",
                "val_l2",
                "val_epe_proxy",
                "val_pvband",
                "val_cost",
                "val_epe_official",
            )
        }
        model.save(str(ROOT / "initial_model.pth"))
        manifest = dict(
            status="running",
            start_epoch=start,
            end_epoch=args.end_epoch,
            physical_gpus=2,
            virtual_ranks=4,
            communication_backend=dist.get_backend(),
            global_episodes_per_epoch=100,
            steps_per_episode=500,
            ppo_updates_per_epoch=25,
            global_transitions_per_ppo_update=2000,
            optimizer_steps_per_ppo_update=16,
            optimizer_steps_per_epoch=400,
            effective_minibatch=256,
            last_minibatch=208,
            physical_microbatch=64,
            gradient_accumulation=2,
            advantage_normalization="per virtual-rank rollout of 500, matching original four-rank training",
            reward_scale_streams=4,
            reward_scale_merge="same four-stream moment average after each PPO update",
            restored_lr=model.optimizer.param_groups[0]["lr"],
            restored_scheduler_epoch=model.scheduler.last_epoch,
            initial_seed=ppo.PPO_SEED,
            arm="opc_only",
            source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        )
        write(ROOT / "manifest.json", manifest)
    dist.barrier()
    started = time.perf_counter()
    for epoch in range(start, args.end_epoch):
        model.policy.train()
        episode_metrics = []
        optim_before = (
            int(next(iter(model.optimizer.state.values()))["step"])
            if model.optimizer.state
            else 0
        )
        for sampler in samplers:
            sampler.set_epoch(epoch)
        indices = [list(s)[:25] for s in samplers]
        assert all(len(ids) == 25 for ids in indices)
        for round_id in range(25):
            rollout_rows = []
            for j in range(2):
                set_rng(rngs[j])
                env = envs[j]
                buffer = buffers[j]
                model.env = env
                index = indices[j][round_id]
                target, _ = dataset[index]
                target = target.squeeze().to(ppo.DEVICE)
                obs, _ = env.reset(target_image=target)
                state = torch.stack(obs).unsqueeze(0)
                info = dict(
                    loss=float(env.last_l2loss_t),
                    epe_proxy=float(env.last_epe_score_t),
                    pvband=float(env.last_pvband_t),
                    sidelobe=float(env.last_sidelobe_t),
                )
                best_cost = model._composite_cost(info)
                best = [info["loss"], info["epe_proxy"], info["pvband"]]
                ep_reward = 0.0
                for t in range(500):
                    action, mask, logp, value = model.select_action(state, env)
                    obs, reward, done, trunc, info = env.step(action)
                    ep_reward += reward
                    assert not done and trunc == (t == 499)
                    if (t + 1) % 100 == 0:
                        write(
                            ROOT / f"rank{ppo.RANK}_rollout.json",
                            dict(
                                epoch=epoch,
                                ppo_update=round_id + 1,
                                virtual_rank=virtual[j],
                                dataset_index=index,
                                rollout_step=t + 1,
                                action_kind=info.get("action_kind"),
                                sraf_pixels=int(env.sraf_mask.sum().item()),
                                unix_time=time.time(),
                                seconds=round(time.perf_counter() - started, 2),
                            ),
                        )
                    nxt = torch.stack(obs).unsqueeze(0)
                    buffer.push(
                        state[0], action, mask, logp, reward, value, done, trunc, nxt[0]
                    )
                    state = nxt
                    cost = model._composite_cost(info)
                    if env.is_l2_safe(info["loss"]) and cost < best_cost:
                        best_cost = cost
                        best = [info["loss"], info["epe_proxy"], info["pvband"]]
                rngs[j] = get_rng()
                episode_metrics.append(best + [ep_reward])
                rollout_rows.append(
                    dict(virtual_rank=virtual[j], dataset_index=index, transitions=500)
                )
            shards = [prepare(model, b, ppo) for b in buffers]
            diag = update(model, shards, rngs, ppo)
            for b in buffers:
                b.clear()
            del shards
            sync_scales(envs)
            model.global_step += 500  # Retain the historical per-virtual-rank counter.
            current_step = int(next(iter(model.optimizer.state.values()))["step"])
            assert current_step == optim_before + (round_id + 1) * 16
            torch.cuda.empty_cache()
            if ppo.RANK == 0:
                event = dict(
                    epoch=epoch,
                    ppo_update=round_id + 1,
                    optimizer_step=current_step,
                    global_step=model.global_step,
                    global_environment_steps=model.global_step * 4,
                    rank0_rollouts=rollout_rows,
                    seconds=round(time.perf_counter() - started, 2),
                    **diag,
                )
                with (ROOT / "updates.jsonl").open("a") as stream:
                    stream.write(json.dumps(event) + "\n")
                write(ROOT / "progress.json", event)
                print("UPDATE", json.dumps(event), flush=True)
            else:
                write(
                    ROOT / f"rank{ppo.RANK}_progress.json",
                    dict(
                        epoch=epoch,
                        ppo_update=round_id + 1,
                        optimizer_step=current_step,
                    ),
                )
            if args.smoke:
                if ppo.RANK == 0:
                    manifest.update(
                        status="smoke_complete",
                        optimizer_step=current_step,
                        global_environment_steps=model.global_step * 4,
                    )
                    write(ROOT / "manifest.json", manifest)
                dist.barrier()
                dist.destroy_process_group()
                return
        means = torch.tensor(
            np.mean(episode_metrics, axis=0), device=ppo.DEVICE, dtype=torch.float64
        )
        dist.all_reduce(means)
        means /= 2
        val = validation(model, envs[0], targets, ppo)
        if ppo.RANK == 0:
            for key, value in zip(
                ("train_l2", "train_epe_proxy", "train_pvband", "train_reward"),
                means.cpu().tolist(),
            ):
                history[key].append(value)
            for key, value in zip(
                (
                    "val_l2",
                    "val_epe_proxy",
                    "val_pvband",
                    "val_cost",
                    "val_epe_official",
                ),
                val,
            ):
                history[key].append(value)
        else:
            history = {"val_cost": [val[3]]}
        model.scheduler.step()
        model.current_epoch = epoch + 1
        save_checkpoint(model, envs, rngs, epoch, history, ppo)
        if ppo.RANK == 0:
            manifest.update(
                completed_epoch=epoch,
                next_epoch=epoch + 1,
                optimizer_step=current_step,
                global_environment_steps=model.global_step * 4,
                elapsed_seconds=round(time.perf_counter() - started, 2),
                best_val_cost=model.best_loss,
                last_validation=val,
            )
            write(ROOT / "manifest.json", manifest)
            print("EPOCH", json.dumps(manifest), flush=True)
    if ppo.RANK == 0:
        if args.end_epoch == 50:
            shutil.copy2(
                ROOT / f"train_epoch{args.end_epoch - 1}.pth", ROOT / "final_net.pth"
            )
        manifest.update(
            status="complete" if args.end_epoch == 50 else "epoch_segment_complete"
        )
        write(ROOT / "manifest.json", manifest)
    dist.barrier()
    dist.destroy_process_group()


def verify(ppo):
    # Independent four-virtual-rank reference vs actual two-rank accumulated update.
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = torch.nn.Linear(7, 13)
            self.actor = torch.nn.Linear(13, 9)
            self.value = torch.nn.Linear(13, 1)

        def forward(self, x, action_masks=None, actions=None):
            z = self.trunk(x).tanh()
            d = torch.distributions.Categorical(
                logits=self.actor(z).masked_fill(~action_masks, -1e4)
            )
            return d.log_prob(actions), self.value(z).squeeze(-1), d.entropy()

    torch.manual_seed(17)
    base = Tiny().to(ppo.DEVICE)
    model = type("Model", (), {})()
    model.policy = copy.deepcopy(base)
    model.policy_ddp = torch.nn.parallel.DistributedDataParallel(
        model.policy, device_ids=[ppo.LOCAL_RANK]
    )
    model.optimizer = torch.optim.Adam(model.policy.parameters(), lr=8e-5)
    reference = copy.deepcopy(base)
    ref_optimizer = torch.optim.Adam(reference.parameters(), lr=8e-5)
    shards = []
    raw_adv = []
    for v in range(4):
        gen = torch.Generator().manual_seed(100 + v)
        states = torch.randn(500, 7, generator=gen)
        masks = torch.rand(500, 9, generator=gen) > 0.2
        masks[:, 0] = True
        actions = torch.zeros(500, dtype=torch.long, device=ppo.DEVICE)
        with torch.no_grad():
            logp, values, _ = base(states.to(ppo.DEVICE), masks.to(ppo.DEVICE), actions)
        rew = torch.randn(500, generator=gen).to(ppo.DEVICE) * 0.1
        nv = torch.cat((values[1:], values[-1:]))
        term = torch.zeros(500, dtype=torch.bool, device=ppo.DEVICE)
        trunc = term.clone()
        trunc[-1] = True
        adv, returns, raw = gae_targets(rew, values, nv, term, trunc, 0.95, 0.95)
        raw_adv.append(raw)
        shards.append(
            dict(
                states=states,
                masks=masks,
                actions=actions,
                logp=logp,
                advantage=adv,
                returns=returns,
                diagnostic={},
            )
        )
    saved = [new_rng(900 + v) for v in range(4)]
    local = [ppo.RANK, ppo.RANK + 2]
    update(
        model, [shards[v] for v in local], [copy.deepcopy(saved[v]) for v in local], ppo
    )
    for _ in range(2):
        orders = []
        for v in range(4):
            set_rng(saved[v])
            orders.append(torch.randperm(500))
            saved[v] = get_rng()
        for start in range(0, 500, 64):
            ref_optimizer.zero_grad()
            for v in range(4):
                loss, _ = ppo_loss(
                    reference, shards[v], orders[v][start : start + 64], ppo
                )
                (loss / 4).backward()
            torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.5)
            ref_optimizer.step()
    error = max(
        float((a - b).abs().max())
        for a, b in zip(model.policy.parameters(), reference.parameters())
    )
    assert error < 2e-6, error
    assert set(int(s["step"]) for s in model.optimizer.state.values()) == {16}
    # Original four-way sampler order, including the layout set used in epoch16.
    orders = [
        list(DistributedSampler(range(14825), num_replicas=4, rank=v, shuffle=True))
        for v in range(4)
    ]
    for v in range(4):
        sampler = DistributedSampler(range(14825), num_replicas=4, rank=v, shuffle=True)
        sampler.set_epoch(16)
        orders[v] = list(sampler)[:25]
    expected = torch.randperm(14825, generator=torch.Generator().manual_seed(16))[
        :100
    ].tolist()
    assert [orders[v][i] for i in range(25) for v in range(4)] == expected
    fake_envs = []
    for v in local:
        scales = {name: ppo.RunningScale() for name in ("l2", "epe", "pv", "sidelobe")}
        for scale in scales.values():
            scale.mean = float(v + 1)
            scale.var = float(v + 1) / 10.0
        e = type("Env", (), {})()
        e.mask = torch.zeros((), device=ppo.DEVICE)
        e.reward_scales = lambda values=scales: values
        fake_envs.append(e)
    sync_scales(fake_envs)
    assert all(
        abs(s.mean - 2.5) < 1e-12 and abs(s.var - 1.5) < 1e-12
        for e in fake_envs
        for s in e.reward_scales().values()
    )
    if ppo.RANK == 0:
        result = dict(
            status="passed",
            two_gpu_allreduce=True,
            communication_backend=dist.get_backend(),
            four_stream_reward_scale_merge=True,
            reference="four virtual ranks, same shards, per-shard GAE normalization and permutations, Adam and gradient clipping",
            max_parameter_error=error,
            optimizer_steps=16,
            global_rollout_transitions=2000,
            effective_minibatches=[256] * 7 + [208],
            sampler_100_layouts_matches_four_rank_epoch16=True,
        )
        write(ROOT / "verification.json", result)
        print("VERIFIED", json.dumps(result), flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
