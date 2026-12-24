"""B18: publishes what every robot does and where every box is, once per second."""

# /warehouse/robots (RobotStatusList) and /warehouse/boxes (BoxStatusList).
# It only reads the brain, it never changes anything.

from warehouse_brain.warehouse_state import AT_DOOR, CARRIED, QUEUE, STORED
from warehouse_interfaces.msg import BoxStatus, BoxStatusList, RobotStatus, RobotStatusList

PERIOD_S = 1.0


class StatusPublisher:
    """Turn the state of the brain into messages."""

    def __init__(self, brain):
        """Create the two topics and the timer on the brain node."""
        self.brain = brain
        self.robots_pub = brain.create_publisher(RobotStatusList, '/warehouse/robots', 1)
        self.boxes_pub = brain.create_publisher(BoxStatusList, '/warehouse/boxes', 1)
        brain.create_timer(PERIOD_S, self.publish)

    def publish(self):
        """Publish both lists."""
        self.robots_pub.publish(RobotStatusList(
            robots=[self.robot_status(robot) for robot in self.brain.robots.values()]))
        self.boxes_pub.publish(BoxStatusList(
            boxes=[self.box_status(box) for box in self.brain.state.boxes.values()]))

    def robot_status(self, robot):
        """Return the message of one robot."""
        msg = RobotStatus(name=robot.name, status=robot.status, tasks=len(robot.tasks))
        if robot.tasks:
            box = robot.tasks[0]
            msg.place = self.brain.next_place(box)
            msg.order_id, msg.box_index = box.order_id, box.box_index
            msg.carrying = box.state == CARRIED
            if robot.status == 'idle':      # it has a task, but a lock or a retry holds it
                msg.status = 'waiting'
        return msg

    def box_status(self, box):
        """Return the message of one box."""
        msg = BoxStatus(order_id=box.order_id, box_index=box.box_index,
                        state=box.state, robot=box.robot or '', level=-1)
        if box.state == STORED:
            msg.place, msg.level = self.brain.state.slots[box.slot]
        elif box.state == CARRIED:
            msg.place = box.robot
        else:
            msg.place = {QUEUE: 'pickup', AT_DOOR: 'door'}.get(box.state, '')
        return msg
