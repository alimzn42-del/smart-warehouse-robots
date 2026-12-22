"""B6: Nav2 (AMCL + planner + controller) and RViz for one robot on our M7 map.

Start warehouse_sim.launch.py first and wait until the robot is in the world, then:
  ros2 launch warehouse_bringup warehouse_nav.launch.py
If the robot was spawned elsewhere, pass the same x_pose, y_pose and yaw here.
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


def write_params(base_file, x, y, yaw):
    """Nav2's default parameters + our changes, written to a temporary file. Returns its path."""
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

    with tempfile.NamedTemporaryFile(
            'w', prefix='warehouse_nav2_', suffix='.yaml', delete=False) as f:
        yaml.safe_dump(params, f)
        return f.name


def start_nav2(context):
    """Runs at launch time, when the values of the launch arguments are known."""
    nav2_dir = get_package_share_directory('nav2_bringup')
    world_dir = get_package_share_directory('warehouse_world')

    x, y, yaw = (float(LaunchConfiguration(name).perform(context))
                 for name in ('x_pose', 'y_pose', 'yaw'))
    params_file = write_params(
        os.path.join(nav2_dir, 'params', 'nav2_params.yaml'), x, y, yaw)

    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(nav2_dir, 'launch', 'bringup_launch.py')),
        launch_arguments={
            'map': os.path.join(world_dir, 'maps', 'map.yaml'),
            'params_file': params_file,
            'use_sim_time': 'true',
        }.items())

    rviz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(nav2_dir, 'launch', 'rviz_launch.py')),
        launch_arguments={'use_sim_time': 'true'}.items())

    return [nav2, rviz]


def generate_launch_description():
    return LaunchDescription([
        # Defaults = default spawn pose in warehouse_sim.launch.py (parking_6_8)
        DeclareLaunchArgument('x_pose', default_value='6.5', description='Start x in the map (m)'),
        DeclareLaunchArgument('y_pose', default_value='8.5', description='Start y in the map (m)'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='Start heading (rad)'),
        OpaqueFunction(function=start_nav2),
    ])