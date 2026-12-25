"""A7: Nav2 Keepout Filter mask server + filter info server (shared by all robots)."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    """Start the keepout mask server, costmap filter info server, and lifecycle manager."""
    bringup_dir = get_package_share_directory('warehouse_bringup')
    world_dir = get_package_share_directory('warehouse_world')

    params_file = os.path.join(bringup_dir, 'config', 'keepout_filter.yaml')
    mask_yaml = os.path.join(world_dir, 'maps', 'keepout_mask.yaml')

    return LaunchDescription([
        Node(
            package='nav2_map_server',
            executable='map_server',
            name='filter_mask_server',
            output='screen',
            parameters=[params_file, {'yaml_filename': mask_yaml}],
        ),
        Node(
            package='nav2_map_server',
            executable='costmap_filter_info_server',
            name='costmap_filter_info_server',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager_costmap_filters',
            output='screen',
            parameters=[{
                'use_sim_time': True,
                'autostart': True,
                'node_names': ['filter_mask_server', 'costmap_filter_info_server'],
            }],
        ),
    ])
