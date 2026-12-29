"""B6, B11: Nav2 (AMCL + planner + controller) for one robot on our M7 map.

One robot (after warehouse_sim.launch.py, when the robot is in the world):
  ros2 launch warehouse_bringup warehouse_nav.launch.py
If the robot was spawned elsewhere, pass the same x_pose, y_pose and yaw here.

Several robots: warehouse_multi_nav.launch.py starts this file once per robot, with a namespace.
"""

import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

# Our changes to Nav2's default parameters (the default value is in the comment)
YAW_GOAL_TOLERANCE = 0.1    # rad (0.25): the robot stops facing the shelf
AMCL_UPDATE_MIN_D = 0.1     # m (0.25): correct the pose after a shorter move
AMCL_UPDATE_MIN_A = 0.1     # rad (0.2): correct the pose after a smaller turn
AMCL_MAX_BEAMS = 180        # (60): lidar beams compared with the map per correction
KEEPOUT_INFLATION_M = 0.45  # m (0.7 for walls): cost slope around the keepout zone
MAX_PATH_ANGLE = 0.5        # rad (1.0): above this angle the critic pushes the robot to face the path.
                            # With 1.0 robots stood up to 50 s before the door and the pickup,
                            # about 50 deg off the path

# Topics written with a full name in Nav2's default parameters. A namespace does not change
# them, so /robotN is added in front. The number is how often each one must be found.
FULL_TOPICS = {'/scan': 2, '/odom': 1, '/local_costmap/published_footprint': 1}


def add_namespace(node, ns, found):
    """Put /ns in front of every FULL_TOPICS value inside node (nested dicts); count them in found."""
    for key, value in node.items():
        if isinstance(value, dict):
            add_namespace(value, ns, found)
        elif isinstance(value, str) and value in FULL_TOPICS:
            node[key] = f'/{ns}{value}'
            found[value] = found.get(value, 0) + 1


def write_params(base_file, ns, x, y, yaw, keepout=True):
    """Nav2's default parameters + our changes, written to a file in /tmp. Returns its path."""
    with open(base_file, encoding='utf-8') as f:
        params = yaml.safe_load(f)

    # AMCL starts at the spawn pose: map coordinates equal Gazebo coordinates (M7)
    amcl = params['amcl']['ros__parameters']
    amcl['set_initial_pose'] = True
    amcl['initial_pose'] = {'x': x, 'y': y, 'z': 0.0, 'yaw': yaw}
    amcl['update_min_d'] = AMCL_UPDATE_MIN_D
    amcl['update_min_a'] = AMCL_UPDATE_MIN_A
    amcl['max_beams'] = AMCL_MAX_BEAMS

    controller = params['controller_server']['ros__parameters']
    controller['general_goal_checker']['yaw_goal_tolerance'] = YAW_GOAL_TOLERANCE
    controller['FollowPath']['PathAngleCritic']['max_angle_to_furthest'] = MAX_PATH_ANGLE

    if keepout:
        for costmap_name in ('global_costmap', 'local_costmap'):
            cm = params[costmap_name][costmap_name]['ros__parameters']
            # Filters run after all plugins, so inflation_layer never sees the zone. The second
            # inflation layer keeps the robot body out and gives the planner a cost slope.
            cm['filters'] = [*cm.get('filters', []), 'keepout_filter', 'keepout_inflation']
            cm['keepout_filter'] = {
                'plugin': 'nav2_costmap_2d::KeepoutFilter',
                'enabled': True,
                'filter_info_topic': '/costmap_filter_info',
            }
            cm['keepout_inflation'] = {
                **cm['inflation_layer'], 'inflation_radius': KEEPOUT_INFLATION_M}

    if ns:
        found = {}
        add_namespace(params, ns, found)
        if found != FULL_TOPICS:
            raise RuntimeError(f'full topic names in {base_file}: found {found}, expected {FULL_TOPICS}')

    # Fixed name: the next launch overwrites it, so files do not pile up
    path = os.path.join(tempfile.gettempdir(), f"warehouse_nav2_{ns or 'robot'}.yaml")
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(params, f)
    return path


def start_nav2(context):
    """Runs at launch time, when the values of the launch arguments are known."""
    nav2_dir = get_package_share_directory('nav2_bringup')
    world_dir = get_package_share_directory('warehouse_world')

    ns = LaunchConfiguration('namespace').perform(context)
    x, y, yaw = (float(LaunchConfiguration(name).perform(context))
                 for name in ('x_pose', 'y_pose', 'yaw'))
    keepout = LaunchConfiguration('keepout').perform(context).lower() == 'true'
    params_file = write_params(
        os.path.join(nav2_dir, 'params', 'nav2_params.yaml'), ns, x, y, yaw, keepout)
    namespace_args = {'namespace': ns, 'use_namespace': 'true' if ns else 'false'}

    bringup_dir = get_package_share_directory('warehouse_bringup')
    actions = []
    if keepout and not ns:
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(bringup_dir, 'launch', 'warehouse_keepout.launch.py'))))
    actions.append(IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(nav2_dir, 'launch', 'bringup_launch.py')),
        launch_arguments={
            **namespace_args,
            'map': os.path.join(world_dir, 'maps', 'map.yaml'),
            'params_file': params_file,
            'use_sim_time': 'true',
        }.items()))

    if LaunchConfiguration('rviz').perform(context) == 'true':
        view = 'nav2_namespaced_view.rviz' if ns else 'nav2_default_view.rviz'
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(nav2_dir, 'launch', 'rviz_launch.py')),
            launch_arguments={
                **namespace_args,
                'rviz_config': os.path.join(nav2_dir, 'rviz', view),
                'use_sim_time': 'true',
            }.items()))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('namespace', default_value='', description='Robot name, empty = none'),
        # Defaults = default spawn pose in warehouse_sim.launch.py (parking_6_8)
        DeclareLaunchArgument('x_pose', default_value='6.5', description='Start x in the map (m)'),
        DeclareLaunchArgument('y_pose', default_value='8.5', description='Start y in the map (m)'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='Start heading (rad)'),
        DeclareLaunchArgument('rviz', default_value='true', description='Open RViz: true or false'),
        DeclareLaunchArgument('keepout', default_value='true', description='Enable keepout filter: true or false'),
        OpaqueFunction(function=start_nav2),
    ])
