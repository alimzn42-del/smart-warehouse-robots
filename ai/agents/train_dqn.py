"""Train the DQN agent on the grid env (task B16).

Run from the repo root:
    python -m ai.agents.train_dqn             # full training, settings in ai/configs/b16_dqn.yaml
    python -m ai.agents.train_dqn --quick     # 4 short days: checks every part runs, and the time per day
    python -m ai.agents.train_dqn --config ai/configs/b16_dqfd.yaml   # DQfD: start from the baseline

DQfD (section `dqfd:` of the config, Hester et al. 2018):
    1. the rule baseline plays demo_days days; its decisions are kept in a separate buffer
    2. pretraining on those decisions only: TD loss + large-margin loss
    3. normal training; every batch has demo_per_batch demo decisions (margin loss on them only)
    init_model (optional): start from a saved pretrained net instead of step 2, so several
    fine-tuning runs start from the very same net.
    pretrain_curve (optional, M15): every 1000 pretraining steps (and at step 0) the greedy
    policy is evaluated on the eval days and written, with the imitation accuracy, to
    <log name>_pretrain.csv. The evaluation uses its own random generator, so the
    pretraining itself is the same with or without it.
env_config (optional): env YAML for demos, training and evaluation (e.g. crushing days);
default: the env's own config.
"""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ai.agents.demos import collect_demos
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
    dq = cfg.get("dqfd", {"enabled": False})
    if args.quick:
        tr.update(episodes=4, learning_starts=100, target_sync_every=50)
        ev.update(every_episodes=2, seeds=ev["seeds"][:2])
        if dq["enabled"]:
            dq.update(demo_days=2, pretrain_steps=200)

    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available: using cpu")
        device = "cpu"
    if cfg.get("deterministic", True):          # same seed -> same result, also on the GPU
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    env_kwargs = {"config_path": REPO_ROOT / cfg["env_config"]} if cfg.get("env_config") else {}
    env = ENVS[cfg["env"]](**env_kwargs)
    agent = DQNAgent(env, cfg["network"]["hidden"], cfg["network"]["dilations"],
                     tr["gamma"], tr["lr"], tr.get("double_dqn", False), device)
    buffer = ReplayBuffer(tr["buffer_capacity"], env.observation_space.shape,
                          env.action_space.n, seed=cfg["seed"])

    model_path, log_path = REPO_ROOT / cfg["output"]["model"], REPO_ROOT / cfg["output"]["log"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = model_path.parent / "checkpoints" / model_path.stem   # one folder per run (M15)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["episode", "epsilon", "train_reward", "decisions", "mean_loss",
                     "eval_reward", "seconds"])

    learn_steps, best = 0, -np.inf
    split = tr.get("split_batch_reward", False)      # M15: same-second decisions share the batch cost

    demos = None
    if dq["enabled"]:
        demos = collect_demos(env, dq["demo_days"], dq["demo_seed_start"], cfg["seed"], split)
        print(f"demos: {len(demos)} baseline decisions from {dq['demo_days']} days")
        if dq.get("init_model"):
            init = torch.load(REPO_ROOT / dq["init_model"], map_location=device)
            agent.online.load_state_dict(init["model"])
            agent.sync_target()
            print(f"start from {dq['init_model']} (no pretraining)")
        else:
            curve = None
            if dq.get("pretrain_curve", False):
                curve_rng = np.random.default_rng(0)       # not the training rng
                curve_file = open(log_path.with_name(log_path.stem + "_pretrain.csv"), "w", newline="")
                curve = csv.writer(curve_file)
                curve.writerow(["step", "imitation_accuracy", "eval_reward"])
                start_eval = evaluate(agent, env, ev["seeds"], curve_rng)
                curve.writerow([0, "", round(start_eval, 2)])
                print(f"pretrain step 0: eval {start_eval:.2f}")
            for step in range(1, dq["pretrain_steps"] + 1):
                agent.learn(None, demos.sample(tr["batch_size"]), dq["margin"], dq["margin_weight"])
                if step % tr["target_sync_every"] == 0:
                    agent.sync_target()
                if step % 1000 == 0 or step == dq["pretrain_steps"]:
                    accuracy = agent.imitation_accuracy(demos.sample(2000))
                    print(f"pretrain step {step}: imitation accuracy {accuracy:.1%}")
                    if curve is not None:
                        step_eval = evaluate(agent, env, ev["seeds"], curve_rng)
                        curve.writerow([step, round(accuracy, 4), round(step_eval, 2)])
                        curve_file.flush()
                        print(f"pretrain step {step}: eval {step_eval:.2f}")
            if curve is not None:
                curve_file.close()
        best = evaluate(agent, env, ev["seeds"], rng)
        torch.save({"model": agent.online.state_dict(), "config": cfg,
                    "episode": -1, "eval_reward": best}, model_path)
        torch.save({"model": agent.online.state_dict(), "config": cfg,
                    "episode": -1, "eval_reward": best}, checkpoint_dir / "pretrained.pt")
        print(f"after pretraining: eval reward {best:.2f}")

    for episode in range(tr["episodes"]):
        start = time.time()
        eps = linear_epsilon(episode, tr["epsilon"]["start"], tr["epsilon"]["end"],
                             tr["epsilon"]["decay_episodes"])
        obs, info = env.reset(seed=tr["train_seed_start"] + episode)
        total, decisions, losses, done = 0.0, 0, [], False
        pending = []      # decisions taken in the same second, reward not shared out yet (M15)
        while not done:
            t0 = info["time_s"]
            mask = info["action_mask"]
            action = agent.act(obs, mask, eps, rng)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            pending.append([obs, mask, action, reward, next_obs, info["action_mask"], terminated])
            # A batch ends when the clock moves (or the day ends). With split_batch_reward,
            # its cost is shared equally by all its decisions, not given to the last one.
            if not split or info["time_s"] != t0 or done:
                if split:
                    share = sum(p[3] for p in pending) / len(pending)
                    for p in pending:
                        p[3] = share
                for p in pending:
                    buffer.add(*p)
                    if len(buffer) >= tr["learning_starts"]:
                        cql_alpha = tr.get("cql_alpha", 0.0)
                        if demos is None:
                            losses.append(agent.learn(buffer.sample(tr["batch_size"]),
                                                      cql_alpha=cql_alpha))
                        else:
                            k = dq["demo_per_batch"]
                            losses.append(agent.learn(
                                buffer.sample(tr["batch_size"] - k), demos.sample(k), dq["margin"],
                                dq.get("finetune_margin_weight", dq["margin_weight"]), cql_alpha))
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