"""B11: our warehouse world in Gazebo + 3 TurtleBot 4 robots (no camera), one namespace each.

Each robot gets its own Gazebo topics (/robotN/scan, /robotN/cmd_vel, ...) and its own
TF tree (/robotN/tf). All robots use the same world coordinates.
Robot names and start poses: config/robots.yaml.

Usage:
  ros2 launch warehouse_bringup warehouse_multi_sim.launch.py
Without the Gazebo window (less load): add gui:=false
Only the first N robots of robots.yaml: add robot_count:=N
"""

import os
from pathlib import Path

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            RegisterEventHandler, TimerAction)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Seconds between two spawns
SPAWN_GAP_S = 2.0

# Gazebo topics written in the TB4 description -> renamed per robot
GZ_TOPICS = {
    '<topic>/cmd_vel</topic>': '<topic>/{ns}/cmd_vel</topic>',
    '<odom_topic>/odom</odom_topic>': '<odom_topic>/{ns}/odom</odom_topic>',
    '<tf_topic>tf</tf_topic>': '<tf_topic>/{ns}/tf</tf_topic>',
    '<topic>joint_states</topic>': '<topic>/{ns}/joint_states</topic>',
    '<topic>scan</topic>': '<topic>/{ns}/scan</topic>',
    '<topic>imu</topic>': '<topic>/{ns}/imu</topic>',
    '<topic>true_pose</topic>': '<topic>/{ns}/true_pose</topic>',
}

# Bridge per robot, same topic name on both sides
# '[' = Gazebo -> ROS, ']' = ROS -> Gazebo
BRIDGE_TOPICS = [
    'scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
    'imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
    'odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
    'tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
    'joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
    'true_pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose',
    'cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
]


def load_robots(context):
    """The first robot_count robots of config/robots.yaml, 0 = all."""
    path = os.path.join(get_package_share_directory('warehouse_bringup'), 'config', 'robots.yaml')
    with open(path, encoding='utf-8') as f:
        robots = yaml.safe_load(f)['robots']
    count = int(LaunchConfiguration('robot_count').perform(context))
    if not 0 <= count <= len(robots):
        raise RuntimeError(f'robot_count is {count}, allowed: 0 (all) to {len(robots)}')
    return robots[:count] if count else robots


def replace_once(text, old, new):
    """Replace old by new; stop with a clear error if old is not found exactly once."""
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f'{old} found {count} times in the TB4 description (expected 1)')
    return text.replace(old, new)


def robot_description(xacro_file, ns):
    """TB4 description with this robot's model name and Gazebo topics."""
    text = xacro.process_file(xacro_file).toxml()
    # Model name in Gazebo: create takes it from here, not from -name
    text = replace_once(text, '<robot name="turtlebot4"', f'<robot name="{ns}"')
    for old, new in GZ_TOPICS.items():
        text = replace_once(text, old, new.format(ns=ns))
    return text


def robot_nodes(xacro_file, ns, x, y, yaw, spawn_delay_s):
    """robot_state_publisher + bridge + delayed spawn for one robot.
    Returns (actions to add, spawn node)."""
    state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        namespace=ns,
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'robot_description': robot_description(xacro_file, ns),
        }],
        remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')])

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='bridge_ros_gz',
        namespace=ns,
        output='screen',
        parameters=[{'use_sim_time': True}],
        arguments=[f'/{ns}/{topic}' for topic in BRIDGE_TOPICS])

    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        parameters=[{'use_sim_time': True}],
        arguments=[
            '-name', ns,
            '-topic', f'/{ns}/robot_description',
            '-x', str(x), '-y', str(y), '-z', '0.01', '-Y', str(yaw),
        ])

    # Start the spawn after spawn_delay_s seconds
    delayed_spawn = TimerAction(period=spawn_delay_s, actions=[spawn])

    return [state_publisher, bridge, delayed_spawn], spawn


def start_simulation(context):
    """Runs at launch time, when the value of robot_count is known."""
    bringup_dir = get_package_share_directory('warehouse_bringup')
    world_dir = get_package_share_directory('warehouse_world')
    tb4_desc_dir = get_package_share_directory('nav2_minimal_tb4_description')
    gz_sim_dir = get_package_share_directory('ros_gz_sim')

    robots = load_robots(context)
    world_file = os.path.join(world_dir, 'worlds', 'warehouse.sdf')
    robot_xacro = os.path.join(bringup_dir, 'urdf', 'turtlebot4_no_camera.urdf.xacro')
    gz_sim_launch = os.path.join(gz_sim_dir, 'launch', 'gz_sim.launch.py')

    # Where Gazebo looks for model:// files (world models, robot meshes)
    world_models_path = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH', os.path.join(world_dir, 'models'))
    robot_meshes_path = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH', str(Path(tb4_desc_dir).parent.resolve()))

    # Gazebo server only (-s): physics and sensors, no window
    gazebo_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gz_sim_launch),
        launch_arguments={'gz_args': f'-s -r {world_file}'}.items())

    # Gazebo window only (-g). Opened after all robots exist: on WSL the window
    # sometimes does not draw robots spawned after it opened.
    gazebo_gui = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gz_sim_launch),
        launch_arguments={'gz_args': '-g'}.items(),
        condition=IfCondition(LaunchConfiguration('gui')))

    # Simulation clock, once for all robots
    clock_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='bridge_clock',
        output='screen',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'])

    actions = [world_models_path, robot_meshes_path, gazebo_server, clock_bridge]
    waiting = {}        # spawn node -> robot name, for the spawns that have not ended yet
    for i, robot in enumerate(robots):
        robot_actions, spawn = robot_nodes(
            robot_xacro, robot['name'], robot['x'], robot['y'], robot['yaw'],
            spawn_delay_s=i * SPAWN_GAP_S)
        actions += robot_actions
        waiting[spawn] = robot['name']

    def on_process_exit(event, exit_context):
        """Report a failed spawn; open the window when all spawns ended, in any order."""
        robot = waiting.pop(event.action, None)
        if robot is None or exit_context.is_shutdown:
            return None
        result = []
        if event.returncode != 0:
            result.append(LogInfo(msg=f'ERROR: spawn of {robot} failed, see the [create] lines above'))
        if not waiting:
            result.append(gazebo_gui)
        return result

    # First in the list, so it is active before the first spawn starts
    actions.insert(0, RegisterEventHandler(OnProcessExit(on_exit=on_process_exit)))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true',
                              description='Open the Gazebo window: true or false'),
        DeclareLaunchArgument('robot_count', default_value='0',
                              description='Use the first N robots of robots.yaml, 0 = all'),
        OpaqueFunction(function=start_simulation),
    ])
