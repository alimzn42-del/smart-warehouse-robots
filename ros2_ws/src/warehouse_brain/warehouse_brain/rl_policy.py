"""B20: the trained model chooses the robot and the storage slot."""

# Same two methods as rule_policy.py. The observation is the one of the training env
# v3_arrival_log (ai/envs/obs_variants.py), built from the state of the brain.

import numpy as np
from warehouse_brain.numpy_net import NumpyNet
from warehouse_brain.rule_policy import RulePolicy
from warehouse_brain.warehouse_state import STORED

ENV_NAME = 'v3_arrival_log'     # the observation below is only right for this env
BATTERY = 1.0                   # full, until the battery of A6 is ready


class RLPolicy(RulePolicy):
    """Choose with the trained network. choose_slot (after 3 failures) stays the rule."""

    def __init__(self, grid, slots, n_robots, model_path):
        """Load the exported model and check that it fits."""
        super().__init__(grid, slots)
        self.net = NumpyNet(model_path)
        data = self.net.data
        if str(data['env']) != ENV_NAME:
            raise ValueError(f"the model was trained on {data['env']}, expected {ENV_NAME}")
        self.channel = {str(name): i for i, name in enumerate(data['channel_names'])}
        self.per_robot = len(slots) + 1         # actions of one robot: every slot + the pickup
        self.check_fit(slots, n_robots)

    def check_fit(self, slots, n_robots):
        """Stop if the model was trained for other robots, another map or other slots."""
        data = self.net.data
        trained = sum(name.startswith('robot_') for name in self.channel)
        if n_robots != trained:
            raise ValueError(f'the model needs {trained} robots, not {n_robots}: use policy rule')
        layout = self.grid.layout
        layers = np.zeros((4, layout.height, layout.width), dtype=np.float32)
        for layer, kinds in enumerate((('wall', 'keepout'), ('shelf_slot',),
                                       ('pickup',), ('delivery_door',))):
            for kind in kinds:
                for x, y in layout.cells.get(kind, []):
                    layers[layer, y, x] = 1.0
        # Slot k of the brain must be action k of the model: same shelf cell and floor
        cells = [(f'shelf_{x}_{y}', floor) for floor, y, x in data['action_cells'][:len(slots)]]
        if not np.array_equal(layers, data['static_layers']) or cells != list(slots):
            raise ValueError('the layout is not the one the model was trained on: use policy rule')

    def outside_training(self, settings):
        """Return why the orders differ from the training days, or an empty text."""
        if 'late_wait_s' not in settings:
            return ''                           # hand-made scenario, nothing to compare
        time_s = settings['late_wait_s'][1] + settings['pickup_error_s']
        trained_s = float(self.net.data['time_norm_s'])
        if time_s == trained_s:
            return ''
        return (f'customers come within {time_s:.0f} s in this scenario, '
                f'within {trained_s:.0f} s in training')

    def choose(self, state, kind, box, robots, batteries=None, charging_info=None):
        """Return (robot name, slot). The slot is None for a door task."""
        obs = self.observation(state, kind, box, robots, batteries, charging_info)
        q = self.net.q_values(obs)
        if not np.isfinite(q).all():        # max() below would hide a nan
            raise ValueError('the model gave a value that is not a number')
        if kind == 'store':
            allowed = state.free_slots()
        else:
            allowed = [box.slot if box.state == STORED else len(self.slot_cost)]
        actions = [r * self.per_robot + k for r in range(len(robots)) for k in allowed]
        best = max(actions, key=lambda action: q[action])
        robot, k = divmod(best, self.per_robot)
        return list(robots)[robot], k if kind == 'store' else None

    def observation(self, state, kind, box, robots, batteries=None, charging_info=None):
        """Return the picture of the warehouse that the network was trained on."""
        data, ch = self.net.data, self.channel
        layout = self.grid.layout
        obs = np.zeros((len(ch), layout.height, layout.width), dtype=np.float32)
        obs[:4] = data['static_layers']                     # walls, shelves, pickup, door

        # Robots: position, battery, and the time to reach this box (on the whole channel)
        targets = self.grid.stops(state, box)[0][0]
        for r, (name, (cell, boxes)) in enumerate(robots.items()):
            level = BATTERY if batteries is None else batteries.get(name, BATTERY)
            obs[ch[f'robot_{r}'], cell[1], cell[0]] = 1.0
            obs[ch[f'battery_{r}'], cell[1], cell[0]] = level
            extra_s, start_cell = (0.0, None) if not charging_info else charging_info.get(
                name, (0.0, None))
            busy_s, end = self.grid.remaining(state, start_cell or cell, boxes)
            walk_s = len(self.grid.path(end, targets)) * self.grid.time['move_cell_s']
            obs[ch[f'busy_{r}']] = min(
                np.log1p((extra_s + busy_s + walk_s) / 30) / np.log1p(1200 / 30), 1.0)

        # Shelves: full floors, and shelves with a box of the same order
        actions = data['action_cells']                      # action -> (Q channel, y, x)
        for k, other in enumerate(state.slot_box):
            if other is not None:
                _, y, x = actions[k]
                obs[ch[f'level_{state.slots[k][1]}_full'], y, x] = 1.0
                if other.order_id == box.order_id:
                    obs[ch['same_order'], y, x] = 1.0

        # Numbers, each on a whole channel, scaled to 0..1
        order = state.orders[box.order_id]
        waiting = {o.customer_id for o in state.orders.values()
                   if o.customer_s is not None and o.delivered_s is None}
        time_left = 0.0 if order.customer_s is not None else order.pickup_time_s - state.now_s
        numbers = {
            'boxes_waiting': len(state.pickup_queue) / data['boxes_waiting_norm'],
            'customers_waiting': len(waiting) / data['customers_waiting_norm'],
            'time_to_customer': time_left / data['time_norm_s'],
            'boxes_coming': (order.total_boxes - order.arrived_boxes) / data['coming_norm'],
            'door_decision': float(kind == 'door'),
        }
        for name, value in numbers.items():
            obs[ch[name]] = np.clip(value, 0.0, 1.0)
        return obs
