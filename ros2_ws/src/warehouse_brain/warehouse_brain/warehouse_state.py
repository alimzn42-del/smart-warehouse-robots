"""M17: state of the warehouse (orders, boxes, shelf slots). Plain Python, no ROS."""

# Same rules as the grid env (ai/envs/warehouse_env_v3.py) and shared/data_contract.md:
# event order, direct delivery (D17), door room, handover.
# Slot number k = shelf index * levels + level, shelves sorted by cell (x, y), as in the grid env.

from dataclasses import dataclass
from typing import Optional

SUPPORTED_CONTRACT_VERSIONS = {'0.4'}

# Box states
QUEUE = 'queue'         # at the pickup point
CARRIED = 'carried'     # on a robot
STORED = 'stored'       # on a shelf
AT_DOOR = 'at_door'
GIVEN = 'given'         # the customer has it


@dataclass(eq=False)
class Box:
    """One box and where it is."""

    order_id: int
    box_index: int
    route: str                      # 'shelf' or 'door', chosen once when the box arrives (D17)
    arrived_s: float
    state: str = QUEUE
    slot: Optional[int] = None      # slot number, reserved from the storage decision on
    robot: Optional[str] = None     # robot that has the task of this box
    stored_s: Optional[float] = None


@dataclass(eq=False)
class Order:
    """One order and its progress."""

    order_id: int
    customer_id: int
    pickup_time_s: float
    total_boxes: int
    arrived_boxes: int = 0
    at_door: int = 0
    door_reserved: bool = False
    completed_s: Optional[float] = None
    customer_s: Optional[float] = None
    customer_seq: Optional[int] = None      # place of customer_arrived in the event list
    delivered_s: Optional[float] = None


class WarehouseState:
    """Reveal the events of a scenario and keep where every box is."""

    def __init__(self, scenario, shelves, levels, door_capacity):
        """Take a scenario (data contract) and the shelves of shelf_coords.yaml."""
        version = scenario['contract_version']
        if version not in SUPPORTED_CONTRACT_VERSIONS:
            raise ValueError(f'unsupported contract_version: {version!r}')
        self.events = scenario['events']
        self.box_capacity = scenario['box_capacity']
        self.door_capacity = door_capacity
        self.next_event = 0
        self.now_s = 0.0            # time of the last reveal_events, for the policy

        names = sorted(shelves, key=lambda name: shelves[name]['cell'])
        self.slots = [(name, level) for name in names for level in range(levels)]
        self.slot_box = [None] * len(self.slots)

        self.orders = {}            # order_id -> Order
        self.boxes = {}             # (order_id, box_index) -> Box
        self.pickup_queue = []      # boxes at the pickup point, oldest first

    # ---- events ----

    def reveal_events(self, now_s):
        """Process every event with time_s <= now_s, in list order; return these events."""
        self.now_s = now_s
        revealed = []
        while (self.next_event < len(self.events)
               and self.events[self.next_event]['time_s'] <= now_s):
            event = self.events[self.next_event]
            self.next_event += 1
            self._process(event)
            revealed.append(event)
        return revealed

    def _process(self, event):
        """Apply one event to the state."""
        kind, data, time_s = event['type'], event['data'], event['time_s']
        order_id = data['order_id']
        if kind == 'order_placed':
            total = -(-data['containers_requested'] // self.box_capacity)
            if total > self.door_capacity:
                raise ValueError(f'order {order_id} has {total} boxes, '
                                 f'the door holds only {self.door_capacity}')
            self.orders[order_id] = Order(
                order_id, data['customer_id'], data['pickup_time_s'], total)
        elif kind == 'box_arrived':
            order = self.orders[order_id]
            order.arrived_boxes += 1
            route = 'door' if order.customer_s is not None else 'shelf'
            box = Box(order_id, data['box_index'], route, time_s)
            self.boxes[(order_id, box.box_index)] = box
            self.pickup_queue.append(box)
        elif kind == 'order_completed':
            self.orders[order_id].completed_s = time_s
        elif kind == 'customer_arrived':
            self.orders[order_id].customer_s = time_s
            self.orders[order_id].customer_seq = self.next_event
        else:
            raise ValueError(f'unknown event type: {kind!r}')

    # ---- decisions ----

    def next_decision(self):
        """Return ('door', box), ('store', box) or None. Door boxes come first."""
        box = self._next_door_box()
        if box is not None:
            return 'door', box
        box = self._next_store_box()
        if box is not None:
            return 'store', box
        return None

    def free_slots(self):
        """Return the numbers of the free slots."""
        return [k for k, box in enumerate(self.slot_box) if box is None]

    def assign_store(self, box, slot, robot):
        """Give a storage task to a robot and reserve the slot."""
        self._reserve_slot(box, slot)
        box.robot = robot

    def assign_door(self, box, robot):
        """Give a door task to a robot and reserve door room for the whole order."""
        self.orders[box.order_id].door_reserved = True
        box.robot = robot

    def change_slot(self, box, slot):
        """Move the reservation of a box to another slot (its shelf cannot be reached)."""
        old = box.slot
        self._reserve_slot(box, slot)
        self.slot_box[old] = None

    def _reserve_slot(self, box, slot):
        """Reserve a free slot for a box."""
        if self.slot_box[slot] is not None:
            raise ValueError(f'slot {slot} is not free')
        self.slot_box[slot] = box
        box.slot = slot

    def _next_store_box(self):
        """Return the next box that needs a slot, or None."""
        if not self.free_slots():
            return None
        waiting = [box for box in self.pickup_queue
                   if box.route == 'shelf' and box.slot is None]
        # Orders that already hold door room come first, so the door never blocks
        for box in waiting:
            if self.orders[box.order_id].door_reserved:
                return box
        return waiting[0] if waiting else None

    def _next_door_box(self):
        """Return the next box to bring to the door, or None. First customer first."""
        door_used = sum(order.total_boxes for order in self.orders.values()
                        if order.door_reserved and order.delivered_s is None)
        waiting = sorted((order for order in self.orders.values()
                          if order.customer_s is not None and order.delivered_s is None),
                         key=lambda order: order.customer_seq)
        for order in waiting:
            if not order.door_reserved:
                if door_used + order.total_boxes > self.door_capacity:
                    continue
                if not self._can_reserve_door(order.order_id):
                    continue
            box = self._door_box_of(order.order_id)
            if box is not None:
                return box
        return None

    def _can_reserve_door(self, order_id):
        """Return False if the order would hold the door while it waits for a slot."""
        waits_for_slot = any(box.order_id == order_id and box.route == 'shelf'
                             and box.slot is None for box in self.pickup_queue)
        on_a_slot = any(box is not None and box.order_id == order_id
                        for box in self.slot_box)
        return not waits_for_slot or on_a_slot

    def _door_box_of(self, order_id):
        """Return a stored or direct box of the order that no robot has yet, or None."""
        for box in self.slot_box:
            if (box is not None and box.order_id == order_id
                    and box.state == STORED and box.robot is None):
                return box
        for box in self.pickup_queue:
            if box.order_id == order_id and box.route == 'door' and box.robot is None:
                return box
        return None

    # ---- box movements, called when the grasp service answers with success ----

    def box_taken(self, box):
        """Record that the robot took the box from the pickup point or from its shelf."""
        if box.state == QUEUE:
            self.pickup_queue.remove(box)
        elif box.state == STORED:
            self.slot_box[box.slot] = None
            box.slot = None
        else:
            raise ValueError(f'box {box.order_id}/{box.box_index} is {box.state}')
        box.state = CARRIED

    def box_stored(self, box, now_s):
        """Record that the robot left the box on its slot."""
        box.state = STORED
        box.stored_s = now_s
        box.robot = None

    def box_at_door(self, box):
        """Record that the robot left the box at the door."""
        box.state = AT_DOOR
        box.robot = None
        self.orders[box.order_id].at_door += 1

    # ---- handover ----

    def hand_over(self, now_s):
        """Deliver every order that is ready (contract 8.2); return the delivered orders."""
        delivered = []
        for order in self.orders.values():
            if (order.delivered_s is None and order.customer_s is not None
                    and order.completed_s is not None
                    and order.at_door == order.total_boxes):
                order.delivered_s = now_s
                for box in self.boxes_of(order.order_id):
                    box.state = GIVEN
                delivered.append(order)
        return delivered

    def boxes_of(self, order_id):
        """Return the arrived boxes of an order."""
        return [box for box in self.boxes.values() if box.order_id == order_id]

    def finished(self):
        """Return True when all events are revealed and all orders delivered."""
        return (self.next_event == len(self.events)
                and all(order.delivered_s is not None for order in self.orders.values()))
