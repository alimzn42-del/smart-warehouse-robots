# Evaluation Results (task A8)

RL (`DQN-CNN`, `b16_g_a99s0_best.pt`) vs `RuleBaseline` on `WarehouseEnvV3` across unseen test seeds `100..109`.

## Normal days (`ai/configs/env_v3.yaml`)
- `comparison_v3.md` — summary (mean ± std) and per-seed Markdown table
- `table_v3.png` — summary table image
- `reward_and_prep_v3.png` — per-seed total reward and mean prep time
- `metrics_summary_v3.png` — aggregate metrics comparison

## Crushing days (`ai/configs/env_v3_crushing.yaml`)
- `comparison_v3_crushing.md` — summary (mean ± std) and per-seed Markdown table
- `table_v3_crushing.png` — summary table image
- `reward_and_prep_v3_crushing.png` — per-seed total reward and mean prep time
- `metrics_summary_v3_crushing.png` — aggregate metrics comparison

## Metrics
- **Terminated days:** Number of days (out of 10) where all orders were delivered before the 6-hour episode limit (`10 / 10` = no timeouts).
- **Orders not delivered:** Total orders left unfinished when the day ended (`0` = 100% delivered).
- **Total reward:** Sum of per-second waiting penalties (`-(customer_wait + box_wait)`); negative values where **higher (closer to 0) is better**.
- **Orders total:** Average number of customer orders per day.
- **Order prep time mean / max (s):** Time a customer waited at the delivery door from arrival until all boxes of their order were handed over (**lower is better**).
  This is counted from the customer's arrival. `shared/data_contract.md` section 8.3 defines preparation time differently: from `max(customer_arrived, order_completed)`. The time shown here is what the contract calls customer waiting time.
- **Storage time mean (s):** Time a shelf box waited from arriving at pickup until a robot placed it on a shelf (**lower is better**).
- **Robot distance (cells):** Total grid cells (meters) walked by all 3 robots combined (**lower is better**).
- **Robot lock wait (s):** Total seconds robots spent waiting for another robot working on the same shared cell (pickup, shelf, door, or charger; **lower is better**).
- **Pickup backlog mean / max (boxes):** Average and peak number of boxes waiting in the pickup queue (**lower is better**).
- **Day end time (s):** Simulated clock time when the final order was delivered (**lower is better**).

> **Note on `mean ± std`:** The first number is the average across the 10 test days (`100..109`), and the number after `±` is the standard deviation—showing how much the values vary from day to day between calm and busy days.
