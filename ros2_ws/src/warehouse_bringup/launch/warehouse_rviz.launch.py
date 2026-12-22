"""B11: RViz for one robot of the full simulation, in its own launch.

Closing RViz ends only this launch; Nav2 of the robots keeps running.
  ros2 launch warehouse_bringup warehouse_rviz.launch.py robot:=robot2
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    nav2_dir = get_package_share_directory('nav2_bringup')
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot', default_value='robot1', description='Robot name from config/robots.yaml'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(nav2_dir, 'launch', 'rviz_launch.py')),
            launch_arguments={
                'namespace': LaunchConfiguration('robot'),
                'use_namespace': 'true',
                'rviz_config': os.path.join(nav2_dir, 'rviz', 'nav2_namespaced_view.rviz'),
                'use_sim_time': 'true',
            }.items()),
    ])
