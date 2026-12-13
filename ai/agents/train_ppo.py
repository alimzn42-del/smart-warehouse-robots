"""Train the PPO agent (learning track L1).

Run from the repo root:
    python -m ai.agents.train_ppo --config ai/configs/l1_ppo.yaml
    python -m ai.agents.train_ppo --config ai/configs/l1_ppo.yaml --quick   # short run check

Same frame as the DQfD reference (l1_dqfd_ref.yaml), only the learning method changes:
    1. the rule baseline plays demo_days days on each env (calm, normal, crushing)
    2. behaviour cloning: the actor learns the baseline's choice (cross-entropy) and the
       critic learns the baseline's discounted return from each state
    3. PPO: the envs take turns day by day; every days_per_update days the advantages are
       computed (GAE) and the net is updated `epochs` times on those days (clip 0.2)
    bc_coef (optional, default 0): during PPO every minibatch also gets the imitation loss on
       baseline decisions x bc_coef, as the DQfD reference keeps demos in every batch.
Rewards are multiplied by reward_scale; evaluation uses the real rewards. The critic loss is
Huber (smooth L1): crushing-day returns are large, and a squared error would drown the actor's
loss in the shared trunk.
Evaluation score: mean over all eval days of (model - baseline) / |baseline| in %.
"""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn.functional import smooth_l1_loss

from ai.agents.demos import play_day_transitions, scaled
from ai.agents.ppo_agent import PPOAgent
from ai.baselines.rule_baseline import RuleBaseline
from ai.envs.obs_variants import ENVS

REPO_ROOT = Path(__file__).resolve().parents[2]


def day_reward(env, player, seed):
    obs, info = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(player(obs, info))
        total += reward
        done = terminated or truncated
    return total


def evaluate(agent, envs, seeds, baseline, rng):
    player = lambda obs, info: agent.act(obs, info["action_mask"], rng, greedy=True)
    gains, means = [], []
    for i, env in enumerate(envs):
        rewards = [day_reward(env, player, s) for s in seeds]
        means.append(float(np.mean(rewards)))
        gains += [100 * (r - baseline[(i, s)]) / abs(baseline[(i, s)]) for r, s in zip(rewards, seeds)]
    return float(np.mean(gains)), means


def discounted_returns(rewards, gamma):
    out, g = np.zeros(len(rewards), dtype=np.float32), 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g
        out[t] = g
    return out


def collect_bc_data(envs, days, seed_start, split, gamma, reward_scale):
    """Baseline days -> arrays obs, masks, actions, returns (scaled)."""
    obs, masks, actions, returns = [], [], [], []
    for env in envs:
        player = RuleBaseline(env)
        for d in range(days):
            day = scaled(play_day_transitions(env, player, seed_start + d, split), reward_scale)
            obs += [t[0] for t in day]
            masks += [t[1] for t in day]
            actions += [t[2] for t in day]
            returns += list(discounted_returns([t[3] for t in day], gamma))
    return (np.asarray(obs, dtype=np.float32), np.asarray(masks, dtype=np.int8),
            np.asarray(actions, dtype=np.int64), np.asarray(returns, dtype=np.float32))


def gae(rewards, values, next_values, terminated, gamma, lam):
    """Advantages of one day (transitions in order)."""
    adv, last = np.zeros(len(rewards), dtype=np.float32), 0.0
    for t in reversed(range(len(rewards))):
        nonterminal = 1.0 - terminated[t]
        delta = rewards[t] + gamma * nonterminal * next_values[t] - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv


def main():
    parser = argparse.ArgumentParser(description="Train the PPO agent (L1)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--quick", action="store_true", help="short run check")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    pp, bc, ev = cfg["ppo"], cfg["bc"], cfg["evaluation"]
    if args.quick:
        pp.update(days=6)
        bc.update(demo_days=2, steps=200)
        ev.update(every_updates=1, seeds=ev["seeds"][:2])

    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available: using cpu")
        device = "cpu"
    if cfg.get("deterministic", True):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    eval_rng = np.random.default_rng(0)

    envs = [ENVS[cfg["env"]](config_path=REPO_ROOT / c) for c in cfg["env_configs"]]
    gamma, lam, scale, split = pp["gamma"], pp["gae_lambda"], pp["reward_scale"], pp["split_batch_reward"]
    agent = PPOAgent(envs[0], cfg["network"]["hidden"], cfg["network"]["dilations"], pp["lr"], device, cfg["network"])

    model_path, log_path = REPO_ROOT / cfg["output"]["model"], REPO_ROOT / cfg["output"]["log"]
    checkpoint_dir = model_path.parent / "checkpoints" / model_path.stem
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["update", "days", "train_reward_mean", "policy_loss", "value_loss", "entropy",
                     "clip_frac", "eval_score_pct"] + [f"eval_env{i}" for i in range(len(envs))]
                    + ["seconds"])

    def save(path, update, score):
        torch.save({"model": agent.net.state_dict(), "config": cfg, "update": update,
                    "eval_score_pct": score}, path)

    baseline = {(i, s): day_reward(env, RuleBaseline(env), s)
                for i, env in enumerate(envs) for s in ev["seeds"]}
    print("baseline on eval days:", [round(float(np.mean([baseline[(i, s)] for s in ev["seeds"]])), 2)
                                     for i in range(len(envs))])

    # 1-2. Behaviour cloning: actor copies the baseline, critic learns its returns.
    obs, masks, actions, returns = collect_bc_data(envs, bc["demo_days"], bc["demo_seed_start"],
                                                   split, gamma, scale)
    print(f"bc data: {len(actions)} baseline decisions, {bc['demo_days']} days per env")
    for step in range(1, bc["steps"] + 1):
        idx = rng.integers(0, len(actions), size=bc["batch_size"])
        o, m, a, g = agent.tensors(obs[idx], masks[idx], actions[idx], returns[idx])
        logp, _, value = agent.evaluate(o, m, a)
        agent.step(-logp.mean() + bc["value_coef"] * smooth_l1_loss(value, g))
        if step % 1000 == 0 or step == bc["steps"]:
            with torch.no_grad():
                idx = rng.integers(0, len(actions), size=2000)
                o, m = agent.tensors(obs[idx], masks[idx])
                logits, _ = agent.heads(o, m)
                acc = float((logits.argmax(dim=1).cpu().numpy() == actions[idx]).mean())
            print(f"bc step {step}: imitation accuracy {acc:.1%}")
    best, means = evaluate(agent, envs, ev["seeds"], baseline, eval_rng)
    save(model_path, 0, best)
    save(checkpoint_dir / "bc.pt", 0, best)
    print(f"after bc: eval score {best:+.2f}% vs baseline, mean rewards {[round(x, 2) for x in means]}")

    # 3. PPO.
    player = lambda obs, info: agent.act(obs, info["action_mask"], rng)
    n_updates = pp["days"] // pp["days_per_update"]
    day_index = 0
    for update in range(1, n_updates + 1):
        start = time.time()
        batch, train_rewards = [], []
        for _ in range(pp["days_per_update"]):
            env = envs[day_index % len(envs)]
            day = play_day_transitions(env, player, pp["train_seed_start"] + day_index, split)
            train_rewards.append(sum(t[3] for t in day))
            batch.append(scaled(day, scale))
            day_index += 1

        # Advantages (GAE) with the net that played these days.
        b_obs, b_masks, b_actions, b_adv, b_ret, b_logp = [], [], [], [], [], []
        with torch.no_grad():
            for day in batch:
                o, m, a, no, nm = agent.tensors([t[0] for t in day], [t[1] for t in day],
                                                [t[2] for t in day], [t[4] for t in day],
                                                [t[5] for t in day])
                logp, _, v = agent.evaluate(o, m, a)
                nm = torch.where(nm.sum(dim=1, keepdim=True) == 0, torch.ones_like(nm), nm)
                _, nv = agent.heads(no, nm)
                v, nv = v.cpu().numpy(), nv.cpu().numpy()
                r = np.array([t[3] for t in day], dtype=np.float32)
                term = np.array([float(t[6]) for t in day], dtype=np.float32)
                adv = gae(r, v, nv, term, gamma, lam)
                b_obs += [t[0] for t in day]
                b_masks += [t[1] for t in day]
                b_actions += [t[2] for t in day]
                b_adv.append(adv)
                b_ret.append(adv + v)
                b_logp.append(logp.cpu().numpy())
        b_obs = np.asarray(b_obs, dtype=np.float32)
        b_masks = np.asarray(b_masks, dtype=np.int8)
        b_actions = np.asarray(b_actions, dtype=np.int64)
        b_adv, b_ret, b_logp = np.concatenate(b_adv), np.concatenate(b_ret), np.concatenate(b_logp)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        # Update: `epochs` passes over the batch, in minibatches.
        stats = []
        for _ in range(pp["epochs"]):
            order = rng.permutation(len(b_actions))
            for s in range(0, len(order), pp["minibatch_size"]):
                idx = order[s:s + pp["minibatch_size"]]
                o, m, a, adv, ret, old = agent.tensors(b_obs[idx], b_masks[idx], b_actions[idx],
                                                       b_adv[idx], b_ret[idx], b_logp[idx])
                logp, entropy, value = agent.evaluate(o, m, a)
                ratio = torch.exp(logp - old)
                clipped = torch.clamp(ratio, 1 - pp["clip"], 1 + pp["clip"])
                policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
                value_loss = smooth_l1_loss(value, ret)
                loss = policy_loss + pp["value_coef"] * value_loss - pp["entropy_coef"] * entropy.mean()
                if pp.get("bc_coef", 0.0):
                    d = rng.integers(0, len(actions), size=len(idx))
                    do, dm, da = agent.tensors(obs[d], masks[d], actions[d])
                    demo_logp, _, _ = agent.evaluate(do, dm, da)
                    loss = loss - pp["bc_coef"] * demo_logp.mean()
                agent.step(loss, pp["max_grad_norm"])
                clip_frac = ((ratio - 1).abs() > pp["clip"]).float().mean()
                stats.append([policy_loss.item(), value_loss.item(), entropy.mean().item(),
                              clip_frac.item()])
        stats = np.mean(stats, axis=0)

        score, means = "", [""] * len(envs)
        if update % ev["every_updates"] == 0:
            score, means = evaluate(agent, envs, ev["seeds"], baseline, eval_rng)
            save(checkpoint_dir / f"update_{update:04d}.pt", update, score)
            if score > best:
                best = score
                save(model_path, update, best)
            score, means = round(score, 2), [round(x, 2) for x in means]
        seconds = round(time.time() - start, 1)
        writer.writerow([update, day_index, round(float(np.mean(train_rewards)), 2)]
                        + [round(float(x), 4) for x in stats] + [score] + means + [seconds])
        log.flush()
        print(f"update {update}/{n_updates} (days {day_index}): train {np.mean(train_rewards):.1f} "
              f"pl={stats[0]:.3f} vl={stats[1]:.3f} ent={stats[2]:.3f} clip={stats[3]:.2f} "
              f"score={score} {means} {seconds}s")
    log.close()
    print(f"best eval score {best:+.2f}% vs baseline, model: {model_path}")


if __name__ == "__main__":
    main()