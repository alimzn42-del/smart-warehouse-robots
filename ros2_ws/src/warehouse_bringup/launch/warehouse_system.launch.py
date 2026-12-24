"""M17: everything the central brain needs: Gazebo + 3 robots, grasp node, Nav2 per robot.

Usage:
  ros2 launch warehouse_bringup warehouse_system.launch.py
Then, in its own terminal (it waits until everything is ready):
  ros2 run warehouse_brain brain_node
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource

# Seconds after the start. Not all at once: it overloads DDS discovery on WSL
# (docs/tasks/M2_tb4_sim_fix_notes.md).
GRASP_DELAY_S = 15.0
NAV_DELAY_S = 25.0


def include(name):
    """Include a launch file of this package."""
    launch_dir = os.path.join(get_package_share_directory('warehouse_bringup'), 'launch')
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(launch_dir, name)))


def generate_launch_description():
    """Simulation first, then the grasp node, then Nav2."""
    return LaunchDescription([
        include('warehouse_multi_sim.launch.py'),
        TimerAction(period=GRASP_DELAY_S, actions=[include('warehouse_grasp.launch.py')]),
        TimerAction(period=NAV_DELAY_S, actions=[include('warehouse_multi_nav.launch.py')]),
    ])
