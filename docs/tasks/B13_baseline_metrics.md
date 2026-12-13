# B13 - Rule baseline + metrics logger

Task: assist slice of grid env v2 (lead: M13). Reviewer: M14.

## Files
| File | What it is |
|---|---|
| `ai/baselines/rule_baseline.py` | `RuleBaseline`: the rule player, same call as the RL agent: `player(obs, info) -> action` |
| `ai/baselines/run_baseline.py` | Runs the baseline on N days and writes the metrics CSV |
| `ai/metrics/episode_metrics.py` | `episode_metrics()`: one day's raw records -> one CSV row; `write_csv()` |
| `ai/envs/warehouse_env_v2.py` | Recording added (see below); one fix to the busy estimate (observation only) |
| `ai/tests/make_env_v2_reference.py` | Records the reference run of the env before the B13 changes (refuses to overwrite without `--force`) |
| `ai/tests/data/env_v2_reference.json` | The reference run: seeds 0-2, lowest allowed action at each decision |
| `ai/tests/test_env_v2_reference.py` | Replays the reference: same action, reward, end and time at every step; records are consistent |
| `ai/tests/test_baseline_metrics.py` | Metrics agree with the episode end; baseline is deterministic; a parking robot with queued work counts as busy |

## Run (from the repo root)
```bash
python -m ai.baselines.run_baseline                      # 10 days, env v2 -> ai/results/baseline_metrics_v2.csv
python -m ai.baselines.run_baseline --env v3             # same on env v3 (batteries, A5) -> baseline_metrics_v3.csv
python -m ai.baselines.run_baseline --seeds 20 --out ai/results/other.csv
python -m ai.tests.test_env_v2_reference
python -m ai.tests.test_baseline_metrics
```
The CSV is generated output and is not committed.

## Baseline rules
The baseline answers exactly the decisions the RL agent gets, with `retrieval_policy: rl`
(same env, same questions; only the decision maker differs, D9).
- Robot (storage and door decisions): the robot that reaches the box first =
  seconds until it is free (`_remaining_s`) + walking time from the cell where its queued work ends.
  A robot walking to park that was already given work in the same second counts as busy
  (its parking walk is dropped when the work starts), so boxes are not stacked on it.
- Slot level (storage only): the free slot level with the lowest
  walk pickup -> slot -> door + 2 x handling time of its level (put and take).
  Lower levels win by themselves through the handling time.
- Ties: lower robot number, lower slot-level number. No randomness.
- The baseline does not use customer timing; keeping good slots for urgent boxes is left to the RL agent (D8).

## Env changes
Written at the moment each event happens, never read by the env's decisions:
- box `arrived_s` (event time), `stored_s` (end of the store work second);
- order `delivered_s` (hand-over second);
- robot `distance` (every move, parking moves included);
- backlog sum and max over seconds, seconds run.
At the last step of a day, `info["episode_records"]` holds these raw facts (`episode_records()`).
Proof that the dynamics did not change: `test_env_v2_reference` (reference recorded before the change;
it compares actions, rewards, ends and times, not observations).

One fix that is not recording: `_remaining_s` (seconds until a robot is free) returned 0 for a robot
walking to park even when it was already given work in the same second. It now counts that work.
This changes the `busy_<r>` observation channel in that case only (seen 7 times in seeds 0-2 with the
baseline). Rewards and env dynamics are unchanged. Models trained on env v2 before this fix (B16)
saw `busy = 0` there.

## Metrics (one CSV row per day)
| Column | Meaning |
|---|---|
| `player`, `seed`, `end` | who played, which day, `terminated` (all orders delivered) or `truncated` (time ran out) |
| `total_reward`, `end_time_s` | sum of rewards; second the day ended |
| `orders_total`, `orders_not_delivered` | orders of the day; orders not handed over |
| `storage_time_mean_s`, `storage_time_max_s` | shelf boxes: arrival at pickup -> placed on the slot |
| `boxes_not_stored` | shelf boxes never placed |
| `prep_time_mean_s`, `prep_time_max_s` | orders whose customer came: customer arrival -> hand-over |
| `distance_cells` | cells walked by all robots |
| `robot_wait_s` | seconds robots waited for a locked work cell (no collisions in the grid env) |
| `backlog_mean`, `backlog_max` | boxes waiting at pickup: mean over seconds, and the worst moment |

Unfinished work: a box not stored or an order not delivered counts until the end of the day
(the wait really happened) and is also counted in its own column. It is never replaced by an average.
Times are rounded to 2 decimals.

## Notes for A8 (evaluation)
Measure the RL agent with the same `episode_metrics()` and `run_episode()` loop, `player="rl"`,
so both players are measured the same way.

## Baseline results (default config, seeds 0-9)
All 10 days `terminated`, 0 orders not delivered; mean customer wait per day 136-206 s.
