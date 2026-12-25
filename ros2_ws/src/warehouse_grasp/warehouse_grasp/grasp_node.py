"""B18: software grasp. Moves boxes in Gazebo: line -> robot -> shelf or door -> gone.

The central brain (M17) decides; this node only carries out one box movement per service call:
  /spawn_box   a box arrives from the line, at the pickup point
  /attach_box  a robot takes a box; the box then follows the robot
  /detach_box  the robot leaves its box on a shelf floor or at the delivery door
  /remove_box  the customer takes a box from the door
Every service can be asked again safely: if the work is already done, the answer is success.
The brain needs this, because an answer can get lost on WSL. A repeated request that comes late,
after a newer one of the same robot, is refused: it would undo the newer work.
Boxes are only visible shapes (no collision, no weight), so they do not disturb the robots.
The shelf hides its boxes from above, so every stored box also has a flat label of the same
colour on top of the shelf: the half towards the pickup = lower floor, towards the door = upper.
"""

import colorsys
import math
import os
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose, PoseStamped
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import DeleteEntity, SetEntityPose, SpawnEntity
from warehouse_interfaces.srv import AttachBox, DetachBox, RemoveBox, SpawnBox
import yaml

BOX_SIZE_M = 0.2
CARRY_Z_M = 0.42        # box centre on a robot: above the lidar, so Nav2 never sees the box
MAX_REACH_M = 0.5       # how close the robot must be to the stop point of a place
# Shelf model, from warehouse_world/tools/generate_world.py
LEVEL_HEIGHT_M = 0.6
BOARD_THICKNESS_M = 0.04
# Boxes at the pickup and the door stand in rows on top of the 0.5 m gate, above the lidar
GATE_HEIGHT_M = 0.5
BOXES_PER_ROW = 4
BOX_GAP_M = 0.24
# Label of a stored box on top of its shelf
LABEL_SIZE_M = (0.34, 0.7, 0.03)
LABEL_OFFSET_M = 0.19       # from the shelf centre: - for the lower floor, + for the upper floor
LABEL_HIDDEN_Z_M = -1.0     # under the ground while the box is not on a shelf
MOVE_TIMEOUT_S = 1.0        # real time; after it, a carried box is moved again without the answer

BOX_SDF = """<sdf version="1.9"><model name="box"><static>true</static><link name="link">
<visual name="visual"><geometry><box><size>{size}</size></box></geometry>
<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse></material></visual>
</link></model></sdf>"""


def make_pose(x, y, z):
    """Pose at a position, without rotation."""
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = float(x), float(y), float(z)
    return pose


def box_name(order_id, box_index):
    """Gazebo name of a box, e.g. box_17_1."""
    return f'box_{order_id}_{box_index}'


def label_name(box):
    """Gazebo name of the label of a box, e.g. label_17_1."""
    return box.replace('box', 'label', 1)


class GraspNode(Node):
    """Keeps where every box is and moves it in Gazebo."""

    def __init__(self):
        """Read the places, connect to Gazebo and offer the four services."""
        super().__init__('grasp_node')
        world = self.declare_parameter('world', 'warehouse').value
        robots = self.declare_parameter('robots', ['robot1', 'robot2', 'robot3']).value

        coords = os.path.join(
            get_package_share_directory('warehouse_world'), 'config', 'shelf_coords.yaml')
        with open(coords, encoding='utf-8') as f:
            data = yaml.safe_load(f)
        self.shelves = data['shelves']
        self.levels = data['shelf_levels']
        self.stations = {'pickup': data['stations']['pickup'][0],
                         'door': data['stations']['delivery_door'][0]}

        # box name -> (place, spot). Place: pickup, door, a shelf or a robot name.
        # Spot: floor of the shelf, or position in the rows at the pickup and the door.
        self.boxes = {}
        self.robot_pose = dict.fromkeys(robots)     # last true pose, None before the first one
        self.last_started = dict.fromkeys(robots, 0.0)      # started_s of the last request
        self.created = {}                           # box that Gazebo has created -> started_s
        self.moving = {}                            # robot -> (last move request, time)

        # Reentrant: a service may wait for Gazebo while other callbacks keep running
        group = ReentrantCallbackGroup()
        self.gz_spawn = self.create_client(
            SpawnEntity, f'/world/{world}/create', callback_group=group)
        self.gz_move = self.create_client(
            SetEntityPose, f'/world/{world}/set_pose', callback_group=group)
        self.gz_delete = self.create_client(
            DeleteEntity, f'/world/{world}/remove', callback_group=group)

        for robot in robots:
            self.create_subscription(
                PoseStamped, f'/{robot}/true_pose',
                lambda msg, robot=robot: self.on_robot_pose(robot, msg.pose), 1,
                callback_group=group)
        for srv, name, callback in ((SpawnBox, 'spawn_box', self.on_spawn),
                                    (AttachBox, 'attach_box', self.on_attach),
                                    (DetachBox, 'detach_box', self.on_detach),
                                    (RemoveBox, 'remove_box', self.on_remove)):
            self.create_service(srv, name, callback, callback_group=group)
        self.get_logger().info(f'ready: {len(self.shelves)} shelves, robots {list(robots)}')

    # ---- places ----

    def free_spot(self, place):
        """Lowest free position in the rows at the pickup or the door."""
        used = {spot for where, spot in self.boxes.values() if where == place}
        return next(i for i in range(len(used) + 1) if i not in used)

    def place_pose(self, place, spot):
        """Pose of a box at a place."""
        if place in self.shelves:
            centre = self.shelves[place]['center']
            z = spot * LEVEL_HEIGHT_M + BOARD_THICKNESS_M + BOX_SIZE_M / 2
            return make_pose(centre['x'], centre['y'], z)
        cell = self.stations[place]
        column, row = spot % BOXES_PER_ROW, spot // BOXES_PER_ROW
        outwards = -0.4 if place == 'pickup' else 0.4       # towards the gate in the outer wall
        return make_pose(cell['x'] + outwards,
                         cell['y'] + (column - (BOXES_PER_ROW - 1) / 2) * BOX_GAP_M,
                         GATE_HEIGHT_M + BOX_SIZE_M / 2 + row * BOX_SIZE_M)

    def label_pose(self, place, spot):
        """Pose of the label of a box: on top of the shelf, or hidden under the ground."""
        if place not in self.shelves:
            return make_pose(0, 0, LABEL_HIDDEN_Z_M)
        centre = self.shelves[place]['center']
        side = -1 if spot == 0 else 1
        return make_pose(centre['x'] + side * LABEL_OFFSET_M, centre['y'],
                         self.levels * LEVEL_HEIGHT_M + LABEL_SIZE_M[2] / 2)

    def reach_error(self, robot, place):
        """Return why the robot cannot reach the place, or an empty string when it can."""
        pose = self.robot_pose[robot]
        if pose is None:
            return f'no true pose of {robot} yet'
        stops = self.shelves[place]['access'] if place in self.shelves else [self.stations[place]]
        distance = min(math.hypot(pose.position.x - stop['x'], pose.position.y - stop['y'])
                       for stop in stops)
        if distance > MAX_REACH_M:
            return f'{robot} is {distance:.2f} m from {place}, the limit is {MAX_REACH_M} m'
        return ''

    def carried_by(self, robot):
        """Name of the box on the robot, or None."""
        return next((box for box, (place, _) in self.boxes.items() if place == robot), None)

    def is_late(self, robot, started_s):
        """Return True for a request that is older than the last one of this robot."""
        if 0 < started_s < self.last_started[robot]:
            return True
        self.last_started[robot] = max(started_s, self.last_started[robot])     # 0 = by hand
        return False

    # ---- Gazebo ----

    def create(self, name, size, color, pose):
        """Ask Gazebo to create a coloured block; returns the future of the answer."""
        request = SpawnEntity.Request()
        request.entity_factory.name = name
        request.entity_factory.sdf = BOX_SDF.format(
            size=' '.join(str(side) for side in size),
            c=' '.join(f'{part:.2f}' for part in color))
        request.entity_factory.pose = pose
        return self.gz_spawn.call_async(request)

    def delete(self, name):
        """Ask Gazebo to delete a block; returns the future of the answer."""
        request = DeleteEntity.Request()
        request.entity.name = name
        request.entity.type = Entity.MODEL
        return self.gz_delete.call_async(request)

    def move(self, box, pose):
        """Ask Gazebo to move a box or a label; returns the future of the answer."""
        request = SetEntityPose.Request()
        request.entity.name = box
        request.entity.type = Entity.MODEL
        request.pose = pose
        return self.gz_move.call_async(request)

    def on_robot_pose(self, robot, pose):
        """Save the robot pose; if it carries a box, move the box along."""
        self.robot_pose[robot] = pose
        box = self.carried_by(robot)
        if box is None:
            return
        last, sent_s = self.moving.get(robot, (None, 0.0))
        if last is not None and not last.done() and time.monotonic() - sent_s < MOVE_TIMEOUT_S:
            return
        carried = make_pose(pose.position.x, pose.position.y, CARRY_Z_M)
        carried.orientation = pose.orientation
        self.moving[robot] = (self.move(box, carried), time.monotonic())

    # ---- services ----

    def answer(self, response, error, done=''):
        """Fill the response and log it. No error text means success."""
        response.success = not error
        response.message = error or done
        if error:
            self.get_logger().warning(f'refused: {error}')
        else:
            self.get_logger().info(done)
        return response

    async def on_spawn(self, request, response):
        """Show a new box at the pickup point."""
        box = box_name(request.order_id, request.box_index)
        if box in self.created:
            if request.started_s != self.created[box]:
                return self.answer(response, f'{box} of an earlier run is still at '
                                             f'{self.boxes[box][0]}: restart the simulation too')
            return self.answer(response, '', f'{box} already exists')
        if not self.gz_spawn.service_is_ready():
            return self.answer(response, 'Gazebo services are not available')
        if box not in self.boxes:
            self.boxes[box] = ('pickup', self.free_spot('pickup'))
        spot = self.boxes[box][1]
        # One colour per order: the golden ratio spreads the hues of neighbouring orders
        color = colorsys.hsv_to_rgb(request.order_id * 0.618 % 1.0, 0.9, 0.95)
        result = await self.create(box, [BOX_SIZE_M] * 3, color, self.place_pose('pickup', spot))
        if not result.success:
            if box not in self.created:
                self.boxes.pop(box, None)
            return self.answer(response, f'Gazebo did not create {box}')
        if box not in self.boxes:       # the answer came after the customer took the box
            return self.answer(response, '', f'{box} is already gone')
        self.created[box] = request.started_s
        await self.create(label_name(box), LABEL_SIZE_M, color, self.label_pose('pickup', spot))
        return self.answer(response, '', f'{box} at pickup')

    def on_attach(self, request, response):
        """Put a box on a robot; it follows from the next robot pose on."""
        robot, box = request.robot, box_name(request.order_id, request.box_index)
        if robot not in self.robot_pose:
            return self.answer(response, f'unknown robot {robot}')
        if self.is_late(robot, request.started_s):
            return self.answer(response, f'late request of {robot} to take {box}')
        if box not in self.boxes:
            return self.answer(response, f'{box} does not exist')
        place = self.boxes[box][0]
        if place == robot:
            return self.answer(response, '', f'{robot} already has {box}')
        if place in self.robot_pose:
            return self.answer(response, f'{box} is already on {place}')
        if self.carried_by(robot):
            return self.answer(response, f'{robot} already carries {self.carried_by(robot)}')
        error = self.reach_error(robot, place)
        if not error:
            self.boxes[box] = (robot, 0)
            if place in self.shelves:
                self.move(label_name(box), self.label_pose(robot, 0))
        return self.answer(response, error, f'{robot} took {box} from {place}')

    async def on_detach(self, request, response):
        """Leave the carried box on a shelf floor or at the door."""
        robot, place = request.robot, request.place
        box = box_name(request.order_id, request.box_index)
        if robot not in self.robot_pose:
            return self.answer(response, f'unknown robot {robot}')
        if self.is_late(robot, request.started_s):
            return self.answer(response, f'late request of {robot} to leave {box}')
        if box not in self.boxes:
            return self.answer(response, f'{box} does not exist')
        where, spot = self.boxes[box]
        # Already there: an earlier request did it, but its answer was lost
        done = where == place and (place == 'door' or spot == request.level)
        if not done:
            if where != robot:
                return self.answer(response, f'{robot} does not carry {box}, it is at {where}')
            if place in self.shelves:
                spot = request.level
                if not 0 <= spot < self.levels:
                    return self.answer(response, f'level {spot} does not exist')
                if (place, spot) in self.boxes.values():
                    return self.answer(response, f'{place} level {spot} is not free')
            elif place == 'door':
                spot = self.free_spot('door')
            else:
                return self.answer(response, f'unknown place {place}')
            error = self.reach_error(robot, place)
            if error:
                return self.answer(response, error)
            self.boxes[box] = (place, spot)     # stops following the robot
        # Also when done: the lost answer may be the one of this move
        result = await self.move(box, self.place_pose(place, spot))
        if not result.success:
            if not done:
                self.boxes[box] = (robot, 0)
            return self.answer(response, f'Gazebo did not move {box}')
        if place in self.shelves:
            await self.move(label_name(box), self.label_pose(place, spot))
        return self.answer(response, '', f'{robot} left {box} at {place}, position {spot}')

    async def on_remove(self, request, response):
        """Delete a box that the customer took from the door."""
        box = box_name(request.order_id, request.box_index)
        if box not in self.boxes:
            return self.answer(response, '', f'{box} is already gone')
        if self.boxes[box][0] != 'door':
            return self.answer(response, f'{box} is not at the door')
        result = await self.delete(box)
        if not result.success:
            return self.answer(response, f'Gazebo did not delete {box}')
        await self.delete(label_name(box))
        self.boxes.pop(box, None)
        self.created.pop(box, None)       # a second run may use the same box number
        return self.answer(response, '', f'{box} given to the customer')


def main():
    """Run the node until Ctrl+C."""
    rclpy.init()
    node = GraspNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
