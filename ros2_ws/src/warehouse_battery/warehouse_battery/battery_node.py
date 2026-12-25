"""ROS 2 battery simulation node with reliable Gazebo floating bars (task A6)."""

from functools import partial
import math
import os

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.parameter import Parameter
from ros_gz_interfaces.srv import SetEntityPose, SpawnEntity
from sensor_msgs.msg import BatteryState
from visualization_msgs.msg import Marker, MarkerArray
from warehouse_battery.battery_tracker import BatteryTracker
import yaml

TICK_S = 0.5
BAR_WIDTH_M = 0.50
BAR_HEIGHT_M = 0.08
BAR_Z_M = 0.85
TEXT_Z_M = 1.02
HIDE_Z_M = -5.0
SEGMENTS = 5
SEG_GAP_M = 0.015
MIN_GZ_MOVE_M = 0.03
MAX_SPAWN_TRIES = 2


def read_yaml(package, name):
    """Read config/<name> from an installed ROS 2 package."""
    path = os.path.join(get_package_share_directory(package), 'config', name)
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def box_sdf(name, sx, sy, sz, r, g, b, a=0.95):
    """Build a visual-only, gravity-free SDF box string."""
    return (
        '<?xml version="1.0"?>'
        f'<sdf version="1.8"><model name="{name}">'
        '<static>false</static>'
        '<link name="link">'
        '<gravity>false</gravity>'
        '<inertial><mass>0.001</mass>'
        '<inertia><ixx>1e-6</ixx><iyy>1e-6</iyy><izz>1e-6</izz></inertia>'
        '</inertial>'
        '<visual name="vis"><geometry>'
        f'<box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box>'
        '</geometry><material>'
        f'<ambient>{r} {g} {b} {a}</ambient>'
        f'<diffuse>{r} {g} {b} {a}</diffuse>'
        f'<emissive>{r * 0.7:.3f} {g * 0.7:.3f} {b * 0.7:.3f} {a}</emissive>'
        '</material></visual></link></model></sdf>'
    )


class BatteryNode(Node):
    """Track robot battery, publish /robotN/battery, and draw Gazebo bars."""

    def __init__(self):
        """Load robots, charger poses, and battery parameters."""
        super().__init__('battery_node', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])

        world = str(self.declare_parameter('world', 'warehouse').value)
        bat_cfg = read_yaml('warehouse_battery', 'battery.yaml')
        max_capacity = float(self.declare_parameter(
            'max_capacity', bat_cfg['max_capacity']).value)
        drain_per_cell = float(self.declare_parameter(
            'drain_per_cell', bat_cfg['drain_per_cell']).value)
        charge_per_second = float(self.declare_parameter(
            'charge_per_second', bat_cfg['charge_per_second']).value)
        low_threshold = float(self.declare_parameter(
            'low_threshold', bat_cfg['low_threshold']).value)
        charge_until = float(self.declare_parameter(
            'charge_until', bat_cfg['charge_until']).value)
        start_battery = float(self.declare_parameter('start_battery', max_capacity).value)
        charger_radius_m = float(self.declare_parameter('charger_radius_m', 0.6).value)
        self.gz_bars_enabled = bool(self.declare_parameter('gazebo_bars', False).value)

        entries = read_yaml('warehouse_bringup', 'robots.yaml')['robots']
        robots = [entry['name'] for entry in entries]
        stations = read_yaml('warehouse_world', 'shelf_coords.yaml')['stations']
        chargers = [(float(p['x']), float(p['y'])) for p in stations['charger']]

        self.tracker = BatteryTracker(
            robot_names=robots,
            charger_points=chargers,
            max_capacity=max_capacity,
            drain_per_cell=drain_per_cell,
            charge_per_second=charge_per_second,
            low_threshold=low_threshold,
            charge_until=charge_until,
            start_battery=start_battery,
            charger_radius_m=charger_radius_m,
        )
        self.was_charging = {name: False for name in robots}
        self.was_low = {name: False for name in robots}

        # Serialized spawn queue + coalesced pose update queue (no dropped Gazebo calls)
        self.gz_queued_robots = set()
        self.gz_ready_entities = set()
        self.gz_spawn_queue = []
        self.gz_spawn_tries = {}
        self.gz_spawning = False
        self.gz_entity_pose = {}        # entity_name -> last sent (x, y, z)
        self.gz_move_pending = {}       # entity_name -> latest desired (x, y, z)
        self.gz_moving = False

        self.group = ReentrantCallbackGroup()
        self.gz_spawn = self.create_client(
            SpawnEntity, f'/world/{world}/create', callback_group=self.group)
        self.gz_move = self.create_client(
            SetEntityPose, f'/world/{world}/set_pose', callback_group=self.group)

        self.publishers_map = {}
        self.marker_pub = self.create_publisher(
            MarkerArray, '/warehouse/battery_markers', 10)

        for name in robots:
            self.publishers_map[name] = self.create_publisher(
                BatteryState, f'/{name}/battery', 10)
            self.create_subscription(
                PoseStamped, f'/{name}/true_pose',
                partial(self.on_pose, name), 10, callback_group=self.group)

        self.last_s = None
        self.create_timer(TICK_S, self.tick, callback_group=self.group)
        self.get_logger().info(
            f'tracking {robots} | chargers={chargers} | start={start_battery:.1f}% '
            f'drain={drain_per_cell}/m charge={charge_per_second}/s '
            f'low<{low_threshold:.0f}% until>={charge_until:.0f}% '
            f'gazebo_bars={self.gz_bars_enabled}')

    def clock_s(self):
        """Return current simulation time in seconds."""
        return self.get_clock().now().nanoseconds * 1e-9

    def on_pose(self, name, msg):
        """Update robot position and distance-based drain."""
        self.tracker.update_pose(name, msg.pose.position.x, msg.pose.position.y)

    def queue_gazebo_bar(self, name, x, y):
        """Queue dark background bar, 5 segments, and charging dot for Gazebo."""
        seg_w = (BAR_WIDTH_M - SEG_GAP_M * (SEGMENTS - 1)) / SEGMENTS
        models = [
            (f'bat_bg_{name}', BAR_WIDTH_M + 0.04, 0.05, BAR_HEIGHT_M + 0.02,
             (0.12, 0.12, 0.12), x, y, BAR_Z_M),
            (f'bat_chg_{name}', 0.09, 0.09, 0.09,
             (0.1, 0.85, 1.0), x, y, HIDE_Z_M),
        ]
        for i in range(SEGMENTS):
            # 0 = red, 1 = orange, 2..4 = green
            color = (0.95, 0.15, 0.15) if i == 0 else (
                (0.95, 0.65, 0.1) if i == 1 else (0.15, 0.9, 0.2))
            offset = -BAR_WIDTH_M / 2.0 + seg_w / 2.0 + i * (seg_w + SEG_GAP_M)
            models.append(
                (f'bat_s{i}_{name}', seg_w, 0.07, BAR_HEIGHT_M,
                 color, x + offset, y, HIDE_Z_M))
        for item in models:
            self.gz_spawn_queue.append(item)
        self.gz_queued_robots.add(name)

    def pump_spawn_queue(self):
        """Spawn one queued Gazebo bar entity at a time."""
        if self.gz_spawning or not self.gz_spawn_queue or not self.gz_spawn.service_is_ready():
            return
        item = self.gz_spawn_queue.pop(0)
        mname, sx, sy, sz, (r, g, b), mx, my, mz = item
        tries = self.gz_spawn_tries.get(mname, 0) + 1
        self.gz_spawn_tries[mname] = tries

        req = SpawnEntity.Request()
        req.entity_factory.name = mname
        req.entity_factory.sdf = box_sdf(mname, sx, sy, sz, r, g, b)
        req.entity_factory.pose.position.x = float(mx)
        req.entity_factory.pose.position.y = float(my)
        req.entity_factory.pose.position.z = float(mz)
        req.entity_factory.pose.orientation.w = 1.0
        self.gz_spawning = True

        def on_done(future):
            self.gz_spawning = False
            try:
                ok = future.result().success
            except Exception:
                ok = False
            if ok:
                self.gz_ready_entities.add(mname)
                self.gz_entity_pose[mname] = (float(mx), float(my), float(mz))
            elif tries < MAX_SPAWN_TRIES:
                self.gz_spawn_queue.append(item)
            else:
                # Entity likely already exists from a previous battery_node run
                self.gz_ready_entities.add(mname)
                self.gz_entity_pose.pop(mname, None)
            self.pump_spawn_queue()

        self.gz_spawn.call_async(req).add_done_callback(on_done)

    def queue_move(self, entity_name, x, y, z):
        """Coalesce pose updates so Gazebo always receives the latest pose."""
        if entity_name not in self.gz_ready_entities:
            return
        prev = self.gz_entity_pose.get(entity_name)
        if prev is not None:
            px, py, pz = prev
            if (math.hypot(x - px, y - py) < MIN_GZ_MOVE_M
                    and abs(z - pz) < 0.01):
                return
        self.gz_move_pending[entity_name] = (float(x), float(y), float(z))

    def pump_move_queue(self):
        """Send one queued SetEntityPose request at a time."""
        if self.gz_moving or not self.gz_move_pending or not self.gz_move.service_is_ready():
            return
        mname, (x, y, z) = self.gz_move_pending.popitem()
        req = SetEntityPose.Request()
        req.entity.name = mname
        req.pose.position.x = x
        req.pose.position.y = y
        req.pose.position.z = z
        req.pose.orientation.w = 1.0
        self.gz_moving = True

        def on_done(future):
            self.gz_moving = False
            try:
                if future.result().success:
                    self.gz_entity_pose[mname] = (x, y, z)
            except Exception:
                pass
            self.pump_move_queue()

        self.gz_move.call_async(req).add_done_callback(on_done)

    def update_gazebo_bar(self, name, charging):
        """Queue minimal position/visibility updates for one robot's bar."""
        if not self.gz_bars_enabled:
            return
        pos = self.tracker.positions.get(name)
        if pos is None:
            return
        x, y = pos
        if name not in self.gz_queued_robots:
            if not self.gz_spawn.service_is_ready():
                return
            self.queue_gazebo_bar(name, x, y)
            return

        frac = max(0.0, min(1.0, self.tracker.fraction(name)))
        lit = max(0, min(SEGMENTS, int(math.ceil(frac * SEGMENTS))))
        seg_w = (BAR_WIDTH_M - SEG_GAP_M * (SEGMENTS - 1)) / SEGMENTS

        self.queue_move(f'bat_bg_{name}', x, y, BAR_Z_M)
        self.queue_move(
            f'bat_chg_{name}', x, y, (BAR_Z_M + 0.12) if charging else HIDE_Z_M)
        for i in range(SEGMENTS):
            offset = -BAR_WIDTH_M / 2.0 + seg_w / 2.0 + i * (seg_w + SEG_GAP_M)
            z = BAR_Z_M if i < lit else HIDE_Z_M
            self.queue_move(f'bat_s{i}_{name}', x + offset, y, z)

    def tick(self):
        """Update charging state, publish BatteryState, RViz & Gazebo bars."""
        now_s = self.clock_s()
        if self.last_s is None:
            self.last_s = now_s
            dt_s = 0.0
        else:
            dt_s = max(0.0, now_s - self.last_s)
            self.last_s = now_s

        self.tracker.step_charge(dt_s)
        stamp = self.get_clock().now().to_msg()

        markers = MarkerArray()
        for idx, (name, pub) in enumerate(self.publishers_map.items()):
            pct = self.tracker.battery[name]
            charging = self.tracker.charging[name]
            low = self.tracker.is_low(name)

            if charging and not self.was_charging[name]:
                self.get_logger().info(f'{name}: charging started ({pct:.1f}%)')
            elif not charging and self.was_charging[name]:
                self.get_logger().info(f'{name}: left charger ({pct:.1f}%)')
            if low and not self.was_low[name]:
                self.get_logger().warning(f'{name}: LOW BATTERY ({pct:.1f}%)')

            self.was_charging[name] = charging
            self.was_low[name] = low

            msg = BatteryState()
            msg.header.stamp = stamp
            msg.percentage = float(self.tracker.fraction(name))
            msg.present = True
            if charging:
                msg.power_supply_status = BatteryState.POWER_SUPPLY_STATUS_CHARGING
            elif self.tracker.is_full(name):
                msg.power_supply_status = BatteryState.POWER_SUPPLY_STATUS_FULL
            else:
                msg.power_supply_status = BatteryState.POWER_SUPPLY_STATUS_DISCHARGING
            pub.publish(msg)

            self.update_gazebo_bar(name, charging)
            markers.markers.extend(
                self.make_bar_markers(name, idx, pct, charging, stamp))

        self.pump_spawn_queue()
        self.pump_move_queue()
        if markers.markers:
            self.marker_pub.publish(markers)

    def make_bar_markers(self, name, idx, pct, charging, stamp):
        """Build RViz background bar, filled bar, and text label."""
        pos = self.tracker.positions.get(name)
        if pos is None:
            return []
        x, y = pos
        frac = max(0.0, min(1.0, self.tracker.fraction(name)))
        base_id = idx * 3

        bg = Marker()
        bg.header.frame_id = 'map'
        bg.header.stamp = stamp
        bg.ns = 'battery_bar_bg'
        bg.id = base_id
        bg.type = Marker.CUBE
        bg.action = Marker.ADD
        bg.lifetime.sec = 2
        bg.pose.position.x = x
        bg.pose.position.y = y
        bg.pose.position.z = BAR_Z_M
        bg.pose.orientation.w = 1.0
        bg.scale.x = BAR_WIDTH_M + 0.04
        bg.scale.y = 0.04
        bg.scale.z = BAR_HEIGHT_M + 0.02
        bg.color.r, bg.color.g, bg.color.b, bg.color.a = 0.15, 0.15, 0.15, 0.85

        fg = Marker()
        fg.header.frame_id = 'map'
        fg.header.stamp = stamp
        fg.ns = 'battery_bar_fg'
        fg.id = base_id + 1
        fg.type = Marker.CUBE
        fg.action = Marker.ADD
        fg.lifetime.sec = 2
        fill_w = max(0.01, BAR_WIDTH_M * frac)
        fg.pose.position.x = x - (BAR_WIDTH_M - fill_w) / 2.0
        fg.pose.position.y = y
        fg.pose.position.z = BAR_Z_M
        fg.pose.orientation.w = 1.0
        fg.scale.x = fill_w
        fg.scale.y = 0.06
        fg.scale.z = BAR_HEIGHT_M
        if charging:
            fg.color.r, fg.color.g, fg.color.b = 0.1, 0.8, 1.0
        elif pct < self.tracker.low_threshold:
            fg.color.r, fg.color.g, fg.color.b = 0.95, 0.2, 0.2
        elif pct < 50.0:
            fg.color.r, fg.color.g, fg.color.b = 0.95, 0.8, 0.1
        else:
            fg.color.r, fg.color.g, fg.color.b = 0.2, 0.9, 0.2
        fg.color.a = 0.95

        txt = Marker()
        txt.header.frame_id = 'map'
        txt.header.stamp = stamp
        txt.ns = 'battery_text'
        txt.id = base_id + 2
        txt.type = Marker.TEXT_VIEW_FACING
        txt.action = Marker.ADD
        txt.lifetime.sec = 2
        txt.pose.position.x = x
        txt.pose.position.y = y
        txt.pose.position.z = TEXT_Z_M
        txt.pose.orientation.w = 1.0
        txt.scale.z = 0.18
        txt.color.r, txt.color.g, txt.color.b, txt.color.a = 1.0, 1.0, 1.0, 1.0
        suffix = ' CHG' if charging else ''
        txt.text = f'{name}: {pct:.0f}%{suffix}'
        return [bg, fg, txt]


def main():
    """Run battery_node until Ctrl+C."""
    rclpy.init()
    node = BatteryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
