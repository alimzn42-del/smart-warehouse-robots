"""Demonstrations for DQfD (task B16): the rule baseline (B13) plays days, its transitions are kept."""
from ai.agents.replay_buffer import ReplayBuffer
from ai.baselines.rule_baseline import RuleBaseline


def collect_demos(env, days, seed_start, buffer_seed=None, split=False):
    """Baseline plays `days` days (seeds seed_start ...); every decision is stored. Never overwritten.
    split: same-second decisions share the batch cost, as in training (M15 split_batch_reward)."""
    player = RuleBaseline(env)
    transitions = []
    for day in range(days):
        obs, info = env.reset(seed=seed_start + day)
        done, pending = False, []
        while not done:
            t0 = info["time_s"]
            mask = info["action_mask"]
            action = player(obs, info)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            pending.append([obs, mask, action, reward, next_obs, info["action_mask"], terminated])
            if not split or info["time_s"] != t0 or done:
                if split:
                    share = sum(p[3] for p in pending) / len(pending)
                    for p in pending:
                        p[3] = share
                transitions += pending
                pending = []
            obs = next_obs
    demos = ReplayBuffer(len(transitions), env.observation_space.shape, env.action_space.n,
                         seed=buffer_seed)
    for t in transitions:
        demos.add(*t)
    return demos
