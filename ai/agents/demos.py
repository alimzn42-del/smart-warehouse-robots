"""Demonstrations for DQfD (task B16): the rule baseline (B13) plays days, its transitions are kept."""
from ai.agents.nstep import nstep
from ai.agents.replay_buffer import ReplayBuffer
from ai.baselines.rule_baseline import RuleBaseline


def play_day_transitions(env, player, seed, split):
    """One day played by player(obs, info) -> action. Returns its 1-step transitions in order.
    split: same-second decisions share the batch cost, as in training (M15 split_batch_reward)."""
    obs, info = env.reset(seed=seed)
    done, pending, day = False, [], []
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
            day += pending
            pending = []
        obs = next_obs
    return day


def scaled(day, scale):
    """Copy of one day's transitions with every reward multiplied by `scale` (reward_scale)."""
    return [t[:3] + [t[3] * scale] + t[4:] for t in day]


def collect_demos(envs, days, seed_start, buffer_seed=None, split=False, n=1, gamma=0.99,
                  reward_scale=1.0):
    """The baseline plays `days` days on each env (seeds seed_start ...). Every decision is
    stored as an n-step transition, in a buffer that is never overwritten."""
    transitions = []
    for env in envs:
        player = RuleBaseline(env)
        for day in range(days):
            day_t = play_day_transitions(env, player, seed_start + day, split)
            transitions += nstep(scaled(day_t, reward_scale), n, gamma)
    demos = ReplayBuffer(len(transitions), envs[0].observation_space.shape,
                         envs[0].action_space.n, seed=buffer_seed)
    for t in transitions:
        demos.add(*t)
    return demos
