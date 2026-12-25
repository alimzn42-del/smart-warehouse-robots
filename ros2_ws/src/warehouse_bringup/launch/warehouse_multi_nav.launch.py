"""B11: Nav2 for every robot in config/robots.yaml, one namespace each, same map and same zero.

Start warehouse_multi_sim.launch.py first and wait for the Gazebo window, then:
  ros2 launch warehouse_bringup warehouse_multi_nav.launch.py
RViz for one robot, in its own terminal: warehouse_rviz.launch.py
"""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import GroupAction, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource

# Seconds between two Nav2 starts. Starting everything at once overloads DDS discovery on WSL
# (docs/tasks/M2_tb4_sim_fix_notes.md).
NAV_GAP_S = 10.0


def generate_launch_description():
    """One delayed warehouse_nav.launch.py per robot."""
    bringup_dir = get_package_share_directory('warehouse_bringup')
    with open(os.path.join(bringup_dir, 'config', 'robots.yaml'), encoding='utf-8') as f:
        robots = yaml.safe_load(f)['robots']

    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(bringup_dir, 'launch', 'warehouse_keepout.launch.py'))),
    ]
    for i, robot in enumerate(robots):
        nav = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(bringup_dir, 'launch', 'warehouse_nav.launch.py')),
            launch_arguments={
                'namespace': robot['name'],
                'x_pose': str(robot['x']),
                'y_pose': str(robot['y']),
                'yaw': str(robot['yaw']),
                'rviz': 'false',
            }.items())
        # GroupAction keeps the arguments of one robot separate from the others
        actions.append(TimerAction(period=i * NAV_GAP_S, actions=[GroupAction([nav])]))
    return LaunchDescription(actions)
