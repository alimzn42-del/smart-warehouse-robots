"""B11: Nav2 for every robot in config/robots.yaml, one namespace each, same map and same zero.

Start warehouse_multi_sim.launch.py first and wait for the Gazebo window, then:
  ros2 launch warehouse_bringup warehouse_multi_nav.launch.py
  ros2 launch warehouse_bringup warehouse_multi_nav.launch.py rviz:=robot2   # + RViz for robot2
"""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

# Seconds between two Nav2 starts. Starting everything at once overloads DDS discovery on WSL
# (docs/tasks/M2_tb4_sim_fix_notes.md).
NAV_GAP_S = 10.0


def start_all(context):
    """One delayed warehouse_nav.launch.py per robot."""
    bringup_dir = get_package_share_directory('warehouse_bringup')
    with open(os.path.join(bringup_dir, 'config', 'robots.yaml'), encoding='utf-8') as f:
        robots = yaml.safe_load(f)['robots']

    rviz_robot = LaunchConfiguration('rviz').perform(context)
    names = [robot['name'] for robot in robots]
    if rviz_robot and rviz_robot not in names:
        raise RuntimeError(f'rviz:={rviz_robot} is not a robot, use one of {names}')

    actions = []
    for i, robot in enumerate(robots):
        nav = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(bringup_dir, 'launch', 'warehouse_nav.launch.py')),
            launch_arguments={
                'namespace': robot['name'],
                'x_pose': str(robot['x']),
                'y_pose': str(robot['y']),
                'yaw': str(robot['yaw']),
                'rviz': 'true' if robot['name'] == rviz_robot else 'false',
            }.items())
        # GroupAction keeps the arguments of one robot separate from the others
        actions.append(TimerAction(period=i * NAV_GAP_S, actions=[GroupAction([nav])]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'rviz', default_value='', description='Name of the robot to show in RViz, empty = no RViz'),
        OpaqueFunction(function=start_all),
    ])
