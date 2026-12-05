# A4 Order Generator

## File List
- `generator.py`: The main scenario generator logic.
- `rules.py`: The 24 validity rules from the contract.
- `validator.py`: Validates scenarios against the rules.
- `run.py`: CLI to generate and validate batches of scenarios.
- `tests/test_order_generator.py`: Unit tests for the generator and validator.

## Default Settings
| Setting | Default | Description |
|---|---|---|
| `box_capacity` | 6 | Containers per box |
| `duration_s` | 7200.0 | New orders placed until this time |
| `peak_start_time_s` | 3600.0 | Calm before, peak after |
| `calm_orders_per_hour` | 6.0 | Arrival rate before peak |
| `peak_orders_per_hour` | 20.0 | Arrival rate during peak |
| `n_customers` | 10 | Number of distinct customers |
| `min_containers` / `max_containers` | 1 / 14 | Per-order range |
| `first_box_delay_s` | [60.0, 180.0] | Order placed -> first box arrives |
| `box_gap_s` | [30.0, 90.0] | Time between boxes of same order |
| `early_customer_share` | 0.3 | Fraction waiting before first box |
| `late_wait_s` | [60.0, 1800.0] | Delay after first box |
| `pickup_error_s` | 300.0 | Stated pickup vs actual arrival |
| `time_decimals` | 1 | Time rounding precision |

## How to Run
`python3 shared/order_generator/run.py 42`
`python3 shared/order_generator/run.py 0-9 --name batch`
`python3 shared/order_generator/run.py 42 --set box_capacity=4 --set early_customer_share=0.5`
