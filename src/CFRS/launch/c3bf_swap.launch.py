"""Launch Gazebo, two side-positioned TurtleBots, and the integrated C3BF controller."""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    gazebo_ros = get_package_share_directory('gazebo_ros')
    tb3_gazebo = get_package_share_directory('turtlebot3_gazebo')
    robot_description = open(os.path.join(tb3_gazebo, 'urdf', 'turtlebot3_burger.urdf')).read()

    gazebo = IncludeLaunchDescription(PythonLaunchDescriptionSource(
        PathJoinSubstitution([gazebo_ros, 'launch', 'gazebo.launch.py'])))

    robots = []
    for index, x, y, yaw in [(1, 0.60, 2.13, 0.0), (2, 3.80, 1.43, math.pi)]:
        namespace = f'TB3_{index}'
        robots.extend([
            Node(package='robot_state_publisher', executable='robot_state_publisher',
                 namespace=namespace, name=f'robot_state_publisher_{index}', output='screen',
                 parameters=[{'robot_description': robot_description, 'use_sim_time': True,
                              'frame_prefix': f'{namespace}/'}]),
            Node(package='gazebo_ros', executable='spawn_entity.py', output='screen',
                 arguments=['-database', 'turtlebot3_burger', '-entity', namespace,
                            '-robot_namespace', namespace, '-x', str(x), '-y', str(y),
                            '-z', '0.01', '-Y', str(yaw)]),
        ])

    controller = TimerAction(period=3.0, actions=[Node(
        package='cfrs', executable='c3bf_controller', name='c3bf_controller', output='screen',
        parameters=[{'use_sim_time': True, 'state_source': LaunchConfiguration('state_source'),
                     'udp_ip': LaunchConfiguration('udp_ip'),
                     'agent_1_namespace': LaunchConfiguration('agent_1_namespace'),
                     'agent_2_namespace': LaunchConfiguration('agent_2_namespace'),
                     'agent_1_marker_a': LaunchConfiguration('agent_1_marker_a'),
                     'agent_1_marker_b': LaunchConfiguration('agent_1_marker_b'),
                     'agent_2_marker_a': LaunchConfiguration('agent_2_marker_a'),
                     'agent_2_marker_b': LaunchConfiguration('agent_2_marker_b')}],
    )])
    return LaunchDescription([
        DeclareLaunchArgument('state_source', default_value='odom',
                              description='odom for Gazebo; mocap for PhaseSpace hardware.'),
        DeclareLaunchArgument('udp_ip', default_value='127.0.0.1',
                              description='IP address running receiver.py/projector.'),
        DeclareLaunchArgument('agent_1_namespace', default_value='TB3_1'),
        DeclareLaunchArgument('agent_2_namespace', default_value='TB3_2'),
        # Defaults are the two marker pairs retained from mission.cpp.
        DeclareLaunchArgument('agent_1_marker_a', default_value='21'),
        DeclareLaunchArgument('agent_1_marker_b', default_value='20'),
        DeclareLaunchArgument('agent_2_marker_a', default_value='9'),
        DeclareLaunchArgument('agent_2_marker_b', default_value='8'),
        gazebo, *robots, controller,
    ])
