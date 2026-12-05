# A4 Order Generator

## How to Run
To generate a single scenario (seed 42):
`python3 shared/order_generator/run.py 42`

To generate a range of scenarios (seeds 0 to 9):
`python3 shared/order_generator/run.py 0-9 --name batch`

By default, files are saved to `~/scenarios`. To save them elsewhere:
`python3 shared/order_generator/run.py 42 --out /tmp/my_scenarios`

To override settings (use multiple `--set` flags):
`python3 shared/order_generator/run.py 42 --set box_capacity=4 --set early_customer_share=0.5`

## Validation
Validate a single scenario file:
`python3 shared/order_generator/validator.py <path_to_scenario.json>`

## Running Tests
`python3 shared/order_generator/tests/test_order_generator.py`
*(Or run `pytest shared/order_generator/tests/`)*
