"""M17: tests of warehouse_state.py on the example scenario of the data contract."""

import json
from pathlib import Path

import pytest
from warehouse_brain.warehouse_state import WarehouseState
import yaml

REPO = Path(__file__).resolve().parents[4]
SCENARIO = REPO / 'shared' / 'order_generator' / 'examples' / 'valid_example.json'
LAYOUT = REPO / 'shared' / 'layout_spec.yaml'
COORDS = REPO / 'ros2_ws' / 'src' / 'warehouse_world' / 'config' / 'shelf_coords.yaml'


def make_state(customer_first=False):
    """Build the state; customer_first puts the customer before the first box."""
    scenario = json.loads(SCENARIO.read_text(encoding='utf-8'))
    if customer_first:
        customer = scenario['events'].pop()
        customer['time_s'] = 50.0
        scenario['events'].insert(1, customer)
    coords = yaml.safe_load(COORDS.read_text(encoding='utf-8'))
    layout = yaml.safe_load(LAYOUT.read_text(encoding='utf-8'))
    return WarehouseState(scenario, coords['shelves'], coords['shelf_levels'],
                          layout['delivery_door_capacity'])


def test_store_then_retrieve():
    """Both boxes are stored, then brought to the door after the customer arrives."""
    state = make_state()
    n_slots = len(state.free_slots())

    state.reveal_events(99.9)
    assert state.next_decision() is None

    for slot, time_s in enumerate((100.0, 160.0)):
        state.reveal_events(time_s)
        kind, box = state.next_decision()
        assert kind == 'store'
        state.assign_store(box, slot, 'robot1')
        assert state.next_decision() is None
        state.box_taken(box)
        state.box_stored(box, time_s + 40.0)
    assert len(state.free_slots()) == n_slots - 2

    # The boxes stay on the shelf until the customer comes
    state.reveal_events(3699.9)
    assert state.next_decision() is None

    state.reveal_events(3700.0)
    tasks = []
    for robot in ('robot1', 'robot2'):
        kind, box = state.next_decision()
        assert kind == 'door'
        state.assign_door(box, robot)
        tasks.append(box)
    assert tasks[0] is not tasks[1]
    assert state.next_decision() is None

    state.box_taken(tasks[0])
    state.box_at_door(tasks[0])
    assert state.hand_over(3750.0) == []
    state.box_taken(tasks[1])
    state.box_at_door(tasks[1])
    assert [order.order_id for order in state.hand_over(3760.0)] == [17]
    assert state.finished()
    assert len(state.free_slots()) == n_slots


def test_direct_delivery():
    """A box goes straight to the door when its customer is already waiting (D17)."""
    state = make_state(customer_first=True)
    state.reveal_events(100.0)
    kind, box = state.next_decision()
    assert kind == 'door'
    assert box.route == 'door'


def test_change_slot():
    """The old slot is free again after the box gets another one."""
    state = make_state()
    state.reveal_events(100.0)
    _, box = state.next_decision()
    state.assign_store(box, 4, 'robot1')
    state.change_slot(box, 7)
    assert box.slot == 7
    assert 4 in state.free_slots()
    assert 7 not in state.free_slots()


def test_reserved_slot_is_refused():
    """Two boxes never get the same slot."""
    state = make_state()
    state.reveal_events(160.0)
    _, first = state.next_decision()
    state.assign_store(first, 0, 'robot1')
    _, second = state.next_decision()
    with pytest.raises(ValueError):
        state.assign_store(second, 0, 'robot2')
