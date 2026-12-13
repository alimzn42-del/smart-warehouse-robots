"""Train the DQN agent on the grid env (task B16).

Run from the repo root:
    python -m ai.agents.train_dqn --config ai/configs/b16_x_n1.yaml
    python -m ai.agents.train_dqn --config ai/configs/b16_x_n1.yaml --quick   # short run check

DQfD (section `dqfd:` of the config, Hester et al. 2018):
    1. the rule baseline plays demo_days days on each env; its decisions are kept in a separate buffer
    2. pretraining on those decisions only: TD loss + large-margin loss
    3. normal training; every batch has demo_per_batch demo decisions (margin loss on them only)
    init_model (optional): start from a saved pretrained net instead of step 2.
env_configs (optional): list of env YAML files (null = the env's own). One model learns all of
them: training days take them in turn; demos and evaluation use each of them.
n_step (optional, default 1): n-step returns, for demos and training.
reward_scale (optional, default 1): rewards are multiplied by it before they are stored (demos
and training), so Q values stay small next to the margin; evaluation uses the real rewards.
Evaluation score: mean over all eval days of (model - baseline) / |baseline| in %, so normal
and crushing days count the same; > 0 = better than the baseline. The best score is saved.
"""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ai.agents.demos import collect_demos, play_day_transitions, scaled
from ai.agents.dqn_agent import DQNAgent, linear_epsilon
from ai.agents.nstep import nstep
from ai.agents.replay_buffer import ReplayBuffer
from ai.baselines.rule_baseline import RuleBaseline
from ai.envs.obs_variants import ENVS

REPO_ROOT = Path(__file__).resolve().parents[2]


def day_reward(env, player, seed):
    """Total reward of one day played by player(obs, info) -> action."""
    obs, info = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(player(obs, info))
        total += reward
        done = terminated or truncated
    return total


def evaluate(agent, envs, seeds, baseline, rng):
    """Greedy policy (ε = 0, no learning) on every env and eval day.
    Returns (score in %, mean reward per env). baseline[(i, seed)] = the baseline's reward."""
    player = lambda obs, info: agent.act(obs, info["action_mask"], 0.0, rng)
    gains, means = [], []
    for i, env in enumerate(envs):
        rewards = [day_reward(env, player, seed) for seed in seeds]
        means.append(float(np.mean(rewards)))
        gains += [100 * (r - baseline[(i, s)]) / abs(baseline[(i, s)]) for r, s in zip(rewards, seeds)]
    return float(np.mean(gains)), means


def main():
    parser = argparse.ArgumentParser(description="Train the DQN agent (B16)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--quick", action="store_true", help="short run check")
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

    env_configs = cfg.get("env_configs") or [cfg.get("env_config")]
    envs = [ENVS[cfg["env"]](**({"config_path": REPO_ROOT / c} if c else {})) for c in env_configs]
    n, gamma, split = tr.get("n_step", 1), tr["gamma"], tr.get("split_batch_reward", False)
    reward_scale = tr.get("reward_scale", 1.0)

    agent = DQNAgent(envs[0], cfg["network"]["hidden"], cfg["network"]["dilations"],
                     gamma, tr["lr"], tr.get("double_dqn", False), device, cfg["network"])
    buffer = ReplayBuffer(tr["buffer_capacity"], envs[0].observation_space.shape,
                          envs[0].action_space.n, seed=cfg["seed"])

    model_path, log_path = REPO_ROOT / cfg["output"]["model"], REPO_ROOT / cfg["output"]["log"]
    checkpoint_dir = model_path.parent / "checkpoints" / model_path.stem
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["episode", "epsilon", "train_reward", "decisions", "mean_loss",
                     "eval_score_pct"] + [f"eval_env{i}" for i in range(len(envs))] + ["seconds"])

    baseline = {(i, s): day_reward(env, RuleBaseline(env), s)
                for i, env in enumerate(envs) for s in ev["seeds"]}
    print("baseline on eval days:", [round(float(np.mean([baseline[(i, s)] for s in ev["seeds"]])), 2)
                                     for i in range(len(envs))])

    def save(path, episode, score):
        torch.save({"model": agent.online.state_dict(), "config": cfg,
                    "episode": episode, "eval_score_pct": score}, path)

    learn_steps, best = 0, -np.inf
    demos = None
    if dq["enabled"]:
        demos = collect_demos(envs, dq["demo_days"], dq["demo_seed_start"], cfg["seed"], split, n, gamma,
                              reward_scale)
        print(f"demos: {len(demos)} baseline decisions, {dq['demo_days']} days per env")
        if dq.get("init_model"):
            init = torch.load(REPO_ROOT / dq["init_model"], map_location=device)
            agent.online.load_state_dict(init["model"])
            agent.sync_target()
            print(f"start from {dq['init_model']} (no pretraining)")
        else:
            for step in range(1, dq["pretrain_steps"] + 1):
                agent.learn(None, demos.sample(tr["batch_size"]), dq["margin"], dq["margin_weight"])
                if step % tr["target_sync_every"] == 0:
                    agent.sync_target()
                if step % 1000 == 0 or step == dq["pretrain_steps"]:
                    accuracy = agent.imitation_accuracy(demos.sample(2000))
                    print(f"pretrain step {step}: imitation accuracy {accuracy:.1%}")
        best, means = evaluate(agent, envs, ev["seeds"], baseline, rng)
        save(model_path, -1, best)
        save(checkpoint_dir / "pretrained.pt", -1, best)
        print(f"after pretraining: eval score {best:+.2f}% vs baseline, mean rewards {[round(m, 2) for m in means]}")

    cql_alpha = tr.get("cql_alpha", 0.0)
    lam = dq.get("finetune_margin_weight", dq.get("margin_weight", 1.0))
    for episode in range(tr["episodes"]):
        start = time.time()
        env = envs[episode % len(envs)]                 # the envs take turns, day by day
        eps = linear_epsilon(episode, tr["epsilon"]["start"], tr["epsilon"]["end"],
                             tr["epsilon"]["decay_episodes"])
        player = lambda obs, info: agent.act(obs, info["action_mask"], eps, rng)
        day = play_day_transitions(env, player, tr["train_seed_start"] + episode, split)
        losses = []
        for t in nstep(scaled(day, reward_scale), n, gamma):   # stored and learned after the day ends
            buffer.add(*t)
            if len(buffer) >= tr["learning_starts"]:
                if demos is None:
                    losses.append(agent.learn(buffer.sample(tr["batch_size"]), cql_alpha=cql_alpha))
                else:
                    k = dq["demo_per_batch"]
                    losses.append(agent.learn(buffer.sample(tr["batch_size"] - k), demos.sample(k),
                                              dq["margin"], lam, cql_alpha))
                learn_steps += 1
                if learn_steps % tr["target_sync_every"] == 0:
                    agent.sync_target()

        score, means = "", [""] * len(envs)
        if (episode + 1) % ev["every_episodes"] == 0:
            score, means = evaluate(agent, envs, ev["seeds"], baseline, rng)
            save(checkpoint_dir / f"day_{episode:04d}.pt", episode, score)
            if score > best:
                best = score
                save(model_path, episode, best)
            score, means = round(score, 2), [round(m, 2) for m in means]
        seconds = round(time.time() - start, 1)
        mean_loss = round(float(np.mean(losses)), 4) if losses else ""
        train_reward = round(sum(t[3] for t in day), 2)
        writer.writerow([episode, round(eps, 3), train_reward, len(day), mean_loss, score] + means + [seconds])
        log.flush()
        print(f"day {episode} (env {episode % len(envs)}): eps={eps:.3f} reward={train_reward} "
              f"decisions={len(day)} loss={mean_loss} score={score} {means} {seconds}s")
    log.close()
    print(f"best eval score {best:+.2f}% vs baseline, model: {model_path}")


if __name__ == "__main__":
    main()
