"""Train the DQN agent on the grid env (task B16).

Run from the repo root:
    python -m ai.agents.train_dqn             # full training, settings in ai/configs/b16_dqn.yaml
    python -m ai.agents.train_dqn --quick     # 4 short days: checks every part runs, and the time per day
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ai.agents.dqn_agent import DQNAgent, linear_epsilon
from ai.agents.replay_buffer import ReplayBuffer
from ai.envs.obs_variants import ENVS

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "ai" / "configs" / "b16_dqn.yaml"


def evaluate(agent, env, seeds, rng):
    """Mean reward per day of the greedy policy (ε = 0, no learning) on fixed days."""
    totals = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(
                agent.act(obs, info["action_mask"], 0.0, rng))
            total += reward
            done = terminated or truncated
        totals.append(total)
    return float(np.mean(totals))


def main():
    parser = argparse.ArgumentParser(description="Train the DQN agent (B16)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--quick", action="store_true", help="4 days, small numbers: a run check")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    tr, ev = cfg["training"], cfg["evaluation"]
    if args.quick:
        tr.update(episodes=4, learning_starts=100, target_sync_every=50)
        ev.update(every_episodes=2, seeds=ev["seeds"][:2])

    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available: using cpu")
        device = "cpu"
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    env = ENVS[cfg["env"]]()
    agent = DQNAgent(env, cfg["network"]["hidden"], cfg["network"]["dilations"],
                     tr["gamma"], tr["lr"], device)
    buffer = ReplayBuffer(tr["buffer_capacity"], env.observation_space.shape,
                          env.action_space.n, seed=cfg["seed"])

    model_path, log_path = REPO_ROOT / cfg["output"]["model"], REPO_ROOT / cfg["output"]["log"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = model_path.parent / "checkpoints"      # one model per evaluation (M15)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["episode", "epsilon", "train_reward", "decisions", "mean_loss",
                     "eval_reward", "seconds"])

    learn_steps, best = 0, -np.inf
    split = tr.get("split_batch_reward", False)      # M15 experiment D (off = original)
    for episode in range(tr["episodes"]):
        start = time.time()
        eps = linear_epsilon(episode, tr["epsilon"]["start"], tr["epsilon"]["end"],
                             tr["epsilon"]["decay_episodes"])
        obs, info = env.reset(seed=tr["train_seed_start"] + episode)
        total, decisions, losses, done = 0.0, 0, [], False
        pending = []      # decisions taken in the same second, reward not shared out yet
        while not done:
            t0 = info["time_s"]
            action = agent.act(obs, info["action_mask"], eps, rng)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            pending.append([obs, action, reward, next_obs, info["action_mask"], terminated])
            # A batch ends when the clock moves (or the day ends). With split_batch_reward,
            # its cost is shared equally by all its decisions, not given to the last one.
            if not split or info["time_s"] != t0 or done:
                if split:
                    share = sum(p[2] for p in pending) / len(pending)
                    for p in pending:
                        p[2] = share
                for p in pending:
                    buffer.add(*p)
                    if len(buffer) >= tr["learning_starts"]:
                        losses.append(agent.learn(buffer.sample(tr["batch_size"])))
                        learn_steps += 1
                        if learn_steps % tr["target_sync_every"] == 0:
                            agent.sync_target()
                pending = []
            obs, total, decisions = next_obs, total + reward, decisions + 1

        eval_reward = ""
        if (episode + 1) % ev["every_episodes"] == 0:
            eval_reward = evaluate(agent, env, ev["seeds"], rng)
            torch.save({"model": agent.online.state_dict(), "config": cfg,
                        "episode": episode, "eval_reward": eval_reward},
                       checkpoint_dir / f"day_{episode:03d}.pt")
            if eval_reward > best:
                best = eval_reward
                torch.save({"model": agent.online.state_dict(), "config": cfg,
                            "episode": episode, "eval_reward": best}, model_path)
            eval_reward = round(eval_reward, 2)
        seconds = round(time.time() - start, 1)
        mean_loss = round(float(np.mean(losses)), 4) if losses else ""
        writer.writerow([episode, round(eps, 3), round(total, 2), decisions, mean_loss,
                         eval_reward, seconds])
        log.flush()
        print(f"day {episode}: eps={eps:.3f} reward={total:.1f} decisions={decisions} "
              f"loss={mean_loss} eval={eval_reward} {seconds}s")
    log.close()
    print(f"best eval reward {best:.2f}, model: {model_path}")


if __name__ == "__main__":
    main()