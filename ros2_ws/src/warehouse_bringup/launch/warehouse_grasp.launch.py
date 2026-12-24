"""B18: software grasp node + the Gazebo services it needs (create, move, delete a model).

Start warehouse_multi_sim.launch.py first, then:
  ros2 launch warehouse_bringup warehouse_grasp.launch.py
Only the first N robots: add robot_count:=N (the same N as in the simulation).
"""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

WORLD = 'warehouse'     # world name inside warehouse.sdf


def load_robots(context):
    """The first robot_count robots of config/robots.yaml, 0 = all."""
    path = os.path.join(get_package_share_directory('warehouse_bringup'), 'config', 'robots.yaml')
    with open(path, encoding='utf-8') as f:
        robots = yaml.safe_load(f)['robots']
    count = int(LaunchConfiguration('robot_count').perform(context))
    if not 0 <= count <= len(robots):
        raise RuntimeError(f'robot_count is {count}, allowed: 0 (all) to {len(robots)}')
    return robots[:count] if count else robots


def start_grasp(context):
    """Runs at launch time, when the value of robot_count is known."""
    robots = [robot['name'] for robot in load_robots(context)]

    service_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='bridge_boxes',
        output='screen',
        arguments=[
            f'/world/{WORLD}/create@ros_gz_interfaces/srv/SpawnEntity',
            f'/world/{WORLD}/set_pose@ros_gz_interfaces/srv/SetEntityPose',
            f'/world/{WORLD}/remove@ros_gz_interfaces/srv/DeleteEntity',
        ])

    grasp = Node(
        package='warehouse_grasp',
        executable='grasp_node',
        output='screen',
        parameters=[{'world': WORLD, 'robots': robots}])

    return [service_bridge, grasp]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot_count', default_value='0',
                              description='Use the first N robots of robots.yaml, 0 = all'),
        OpaqueFunction(function=start_grasp),
    ])
