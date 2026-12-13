"""Fixed test scenarios for the learning track (L1): every model is judged on the same days.

Day types (env configs, all with the charging rules R1/R2):
    calm      6 orders/h all day        ai/configs/env_v3_calm.yaml
    normal   20 orders/h in the peak    ai/configs/env_v3.yaml
    crushing 40 orders/h in the peak    ai/configs/env_v3_crushing.yaml
Scenarios: one per day type, plus "mix": in every 20 days, 9 crushing, 9 normal, 2 calm.

Seeds (D24 rule: days for choosing a model are never the final test days):
    choice: calm / normal / crushing 0-19, mix 20-39
    test:   calm / normal / crushing 100-119, mix 200-219 (run once per final model)
Training days stay 1000+, demonstrations 5000+.
"""
from pathlib import Path

from ai.envs.obs_variants import ENVS

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_CONFIGS = {
    "calm": REPO_ROOT / "ai" / "configs" / "env_v3_calm.yaml",
    "normal": REPO_ROOT / "ai" / "configs" / "env_v3.yaml",
    "crushing": REPO_ROOT / "ai" / "configs" / "env_v3_crushing.yaml",
}
SCENARIOS = ("calm", "normal", "crushing", "mix")
FIRST_SEED = {"choice": {"calm": 0, "normal": 0, "crushing": 0, "mix": 20},
              "test": {"calm": 100, "normal": 100, "crushing": 100, "mix": 200}}
DAYS = 20


def mix_day_type(i):
    """Day type of the i-th day (0-19) of a mix block: 9 crushing, 9 normal, 2 calm."""
    i %= 20
    return "crushing" if i < 9 else "normal" if i < 18 else "calm"


def days(scenario, split):
    """[(day_type, seed), ...] of one scenario."""
    first = FIRST_SEED[split][scenario]
    if scenario == "mix":
        return [(mix_day_type(i), first + i) for i in range(DAYS)]
    return [(scenario, first + i) for i in range(DAYS)]


def make_env(env_name, day_type, **kwargs):
    return ENVS[env_name](config_path=ENV_CONFIGS[day_type], **kwargs)


def play_day(env, player, seed):
    """Total reward of one day; player(obs, info) -> action."""
    obs, info = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(player(obs, info))
        total += reward
        done = terminated or truncated
    return total


def evaluate(env_name, make_player, split, scenarios=SCENARIOS):
    """{scenario: [(day_type, seed, reward), ...]}. make_player(env) -> player(obs, info)."""
    envs, players, results = {}, {}, {}
    for scenario in scenarios:
        rows = []
        for day_type, seed in days(scenario, split):
            if day_type not in envs:
                envs[day_type] = make_env(env_name, day_type)
                players[day_type] = make_player(envs[day_type])
            rows.append((day_type, seed, play_day(envs[day_type], players[day_type], seed)))
        results[scenario] = rows
    return results