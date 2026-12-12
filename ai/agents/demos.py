"""Demonstrations for DQfD (task B16): the rule baseline (B13) plays days, its transitions are kept."""
from ai.agents.replay_buffer import ReplayBuffer
from ai.baselines.rule_baseline import RuleBaseline


def collect_demos(env, days, seed_start, buffer_seed=None):
    """Baseline plays `days` days (seeds seed_start ...); every decision is stored. Never overwritten."""
    player = RuleBaseline(env)
    steps_per_day = []
    transitions = []
    for day in range(days):
        obs, info = env.reset(seed=seed_start + day)
        done, n = False, 0
        while not done:
            mask = info["action_mask"]
            action = player(obs, info)
            next_obs, reward, terminated, truncated, info = env.step(action)
            transitions.append((obs, mask, action, reward, next_obs, info["action_mask"], terminated))
            obs, done, n = next_obs, terminated or truncated, n + 1
        steps_per_day.append(n)
    demos = ReplayBuffer(len(transitions), env.observation_space.shape, env.action_space.n,
                         seed=buffer_seed)
    for t in transitions:
        demos.add(*t)
    return demos
