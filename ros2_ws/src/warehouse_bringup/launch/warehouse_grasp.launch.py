"""B18: software grasp node + the Gazebo services it needs (create, move, delete a model).

Start warehouse_multi_sim.launch.py first, then:
  ros2 launch warehouse_bringup warehouse_grasp.launch.py
"""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

WORLD = 'warehouse'     # world name inside warehouse.sdf


def generate_launch_description():
    bringup_dir = get_package_share_directory('warehouse_bringup')
    with open(os.path.join(bringup_dir, 'config', 'robots.yaml'), encoding='utf-8') as f:
        robots = [robot['name'] for robot in yaml.safe_load(f)['robots']]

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

    return LaunchDescription([service_bridge, grasp])
