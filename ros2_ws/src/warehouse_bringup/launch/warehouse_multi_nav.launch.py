"""B11: Nav2 for every robot in config/robots.yaml, one namespace each, same map and same zero.

Start warehouse_multi_sim.launch.py first and wait for the Gazebo window, then:
  ros2 launch warehouse_bringup warehouse_multi_nav.launch.py
Only the first N robots: add robot_count:=N (the same N as in the simulation).
Disable keepout filter: add keepout:=false.
RViz for one robot, in its own terminal: warehouse_rviz.launch.py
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


def load_robots(context):
    """The first robot_count robots of config/robots.yaml, 0 = all."""
    path = os.path.join(get_package_share_directory('warehouse_bringup'), 'config', 'robots.yaml')
    with open(path, encoding='utf-8') as f:
        robots = yaml.safe_load(f)['robots']
    count = int(LaunchConfiguration('robot_count').perform(context))
    if not 0 <= count <= len(robots):
        raise RuntimeError(f'robot_count is {count}, allowed: 0 (all) to {len(robots)}')
    return robots[:count] if count else robots


def start_navigation(context):
    """One delayed warehouse_nav.launch.py per robot, plus shared keepout servers if enabled."""
    bringup_dir = get_package_share_directory('warehouse_bringup')
    keepout = LaunchConfiguration('keepout').perform(context).lower() == 'true'
    actions = []
    if keepout:
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(bringup_dir, 'launch', 'warehouse_keepout.launch.py'))))
    for i, robot in enumerate(load_robots(context)):
        nav = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(bringup_dir, 'launch', 'warehouse_nav.launch.py')),
            launch_arguments={
                'namespace': robot['name'],
                'x_pose': str(robot['x']),
                'y_pose': str(robot['y']),
                'yaw': str(robot['yaw']),
                'rviz': 'false',
                'keepout': 'true' if keepout else 'false',
            }.items())
        # GroupAction keeps the arguments of one robot separate from the others
        actions.append(TimerAction(period=i * NAV_GAP_S, actions=[GroupAction([nav])]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot_count', default_value='0',
                              description='Use the first N robots of robots.yaml, 0 = all'),
        DeclareLaunchArgument('keepout', default_value='true',
                              description='Enable keepout filter: true or false'),
        OpaqueFunction(function=start_navigation),
    ])
