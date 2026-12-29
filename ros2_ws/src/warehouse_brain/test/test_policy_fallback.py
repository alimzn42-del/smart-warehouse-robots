"""M20: the rules take over when the model fails."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_brain_charging import make_fake_brain
from test_rl_policy import MODEL
from warehouse_brain.rl_policy import RLPolicy
from warehouse_brain.rule_policy import RulePolicy


def make_brain(model, settings=None):
    """Build a brain without ROS that starts with this model file."""
    node, _ = make_fake_brain()
    errors = []
    node.get_logger = lambda: SimpleNamespace(
        info=lambda text: None, warning=lambda text: None, error=errors.append)
    node.declare_parameter = lambda name, default: SimpleNamespace(value=str(model))
    node.policy = node.make_policy('rl', settings or {})
    return node, errors


def test_good_model_stays():
    """A model that works is used, without an error."""
    node, errors = make_brain(MODEL)
    node.state.reveal_events(160.0)
    node.give_tasks()
    assert isinstance(node.policy, RLPolicy)
    assert not errors


@pytest.mark.parametrize('content', [None, b'not a model'])
def test_bad_file_at_the_start(tmp_path, content):
    """No file or a damaged file: the brain starts with the rules."""
    path = tmp_path / 'model.npz'
    if content is not None:
        path.write_bytes(content)
    node, errors = make_brain(path)
    assert type(node.policy) is RulePolicy
    assert len(errors) == 1


def test_missing_array_at_the_start(tmp_path):
    """A file without time_norm_s: it is first read for a scenario of the generator."""
    with np.load(MODEL) as file:
        data = {name: file[name] for name in file.files if name != 'time_norm_s'}
    path = tmp_path / 'model.npz'
    np.savez(path, **data)
    node, errors = make_brain(path, {'late_wait_s': [60, 3600], 'pickup_error_s': 0})
    assert type(node.policy) is RulePolicy
    assert len(errors) == 1


def test_nan_during_the_run(tmp_path):
    """A model with nan weights starts, fails at the first decision, and the rules decide."""
    with np.load(MODEL) as file:
        data = dict(file)
    data['bias_0'] = np.full_like(data['bias_0'], np.nan)
    path = tmp_path / 'model.npz'
    np.savez(path, **data)
    node, errors = make_brain(path)
    assert isinstance(node.policy, RLPolicy)

    node.state.reveal_events(160.0)
    kind, box = node.state.next_decision()
    robot = node.robots['robot1']
    view = {'robot1': (node.grid.cell_at(robot.x, robot.y), [])}
    expected = RulePolicy(node.grid, node.state.slots).choose(node.state, kind, box, view)
    node.give_tasks()
    assert type(node.policy) is RulePolicy
    assert len(errors) == 1                     # once, not at every decision
    assert robot.tasks[0] is box
    assert box.slot == expected[1]


def test_exception_during_the_run():
    """Any error inside the model gives the decision to the rules."""
    node, errors = make_brain(MODEL)

    def broken(obs):
        raise RuntimeError('broken')
    node.policy.net.q_values = broken
    node.state.reveal_events(160.0)
    node.give_tasks()
    assert type(node.policy) is RulePolicy
    assert 'broken' in errors[0]
    assert node.robots['robot1'].tasks
