"""B5: our warehouse world in Gazebo + one TurtleBot 4 (no camera).

Usage:
  ros2 launch warehouse_bringup warehouse_sim.launch.py
  ros2 launch warehouse_bringup warehouse_sim.launch.py x_pose:=7.5 y_pose:=8.5
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            IncludeLaunchDescription, LogInfo, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    # Installed package folders
    bringup_dir = get_package_share_directory('warehouse_bringup')
    world_dir = get_package_share_directory('warehouse_world')
    tb4_sim_dir = get_package_share_directory('nav2_minimal_tb4_sim')
    tb4_desc_dir = get_package_share_directory('nav2_minimal_tb4_description')
    gz_sim_dir = get_package_share_directory('ros_gz_sim')

    world_file = os.path.join(world_dir, 'worlds', 'warehouse.sdf')
    robot_xacro = os.path.join(bringup_dir, 'urdf', 'turtlebot4_no_camera.urdf.xacro')
    gz_sim_launch = os.path.join(gz_sim_dir, 'launch', 'gz_sim.launch.py')

    # Launch arguments: spawn pose (default = parking_6_8)
    x_pose = LaunchConfiguration('x_pose')
    y_pose = LaunchConfiguration('y_pose')
    yaw = LaunchConfiguration('yaw')

    declare_x = DeclareLaunchArgument(
        'x_pose', default_value='6.5', description='Spawn x in the world (m)')
    declare_y = DeclareLaunchArgument(
        'y_pose', default_value='8.5', description='Spawn y in the world (m)')
    declare_yaw = DeclareLaunchArgument(
        'yaw', default_value='0.0', description='Spawn heading (rad)')

    # Where Gazebo looks for model:// files
    world_models_path = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH', os.path.join(world_dir, 'models'))
    robot_meshes_path = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH', str(Path(tb4_desc_dir).parent.resolve()))

    # 1. Gazebo server only (-s) with our world (-r = start running), no window
    gazebo_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gz_sim_launch),
        launch_arguments={'gz_args': f'-s -r {world_file}'}.items())

    # 2. Robot description (no camera) on the robot_description topic
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'robot_description': ParameterValue(
                Command(['xacro ', robot_xacro]), value_type=str),
        }])

    # 3. Spawn the robot from robot_description + ROS <-> Gazebo bridge
    spawn_robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(tb4_sim_dir, 'launch', 'spawn_tb4.launch.py')),
        launch_arguments={
            'use_sim_time': 'true',
            'robot_name': 'turtlebot4',
            'x_pose': x_pose,
            'y_pose': y_pose,
            'z_pose': '0.01',
            'yaw': yaw,
        }.items())

    # 4. Gazebo window (-g), opened after the robot exists: on WSL the window
    #    sometimes does not draw a robot spawned after it opened.
    gazebo_gui = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gz_sim_launch),
        launch_arguments={'gz_args': '-g'}.items())

    def open_gui_after_spawn(event, context):
        """Runs when any process ends; opens the window when it was the spawn ('create')."""
        if not event.process_name.startswith('create') or context.is_shutdown:
            return None
        if event.returncode != 0:
            return [LogInfo(msg='ERROR: spawn failed, see the [create] lines above'), gazebo_gui]
        return [gazebo_gui]

    open_gui = RegisterEventHandler(OnProcessExit(on_exit=open_gui_after_spawn))

    return LaunchDescription([
        declare_x, declare_y, declare_yaw,
        world_models_path, robot_meshes_path,
        open_gui,
        gazebo_server,
        robot_state_publisher,
        spawn_robot,
    ])
