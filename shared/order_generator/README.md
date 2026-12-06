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
Run every command from the repo root. The scripts use relative imports, so
`run.py` and `validator.py` must be started as modules (`python3 -m ...`);
`python3 shared/order_generator/run.py` fails with `ImportError`.

To generate a single scenario (seed 42), saved to `~/scenarios`:
```
python3 -m shared.order_generator.run 42
```

To generate a range of scenarios (seeds 0 to 9):
```
python3 -m shared.order_generator.run 0-9 --name batch
```

To save them elsewhere:
```
python3 -m shared.order_generator.run 42 --out /tmp/scenarios
```

To override settings (one `--set` per setting, values are JSON):
```
python3 -m shared.order_generator.run 42 --set box_capacity=4 --set early_customer_share=0.5
```

## Validation
Validate a single scenario file (here the example from the contract):
```
python3 -m shared.order_generator.validator shared/order_generator/examples/valid_example.json
```
It prints `OK (rules 1-24)` or `INVALID` with one line per problem. Python may also print a
harmless `RuntimeWarning` from `runpy`, because the package `__init__.py` already imports
`validator`.

## Running Tests
```
python3 -m pytest shared/order_generator/tests/
```
or, without pytest:
```
python3 shared/order_generator/tests/test_order_generator.py
```
