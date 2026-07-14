"""Run the integrated C3BF side swap from PhaseSpace data, without Gazebo."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    controller = Node(
        package='cfrs', executable='c3bf_controller', name='c3bf_controller', output='screen',
        parameters=[{
            'state_source': 'mocap',
            'udp_ip': LaunchConfiguration('udp_ip'),
            # Defaults match the marker pairs currently retained in mission.cpp.
            'agent_1_namespace': LaunchConfiguration('agent_1_namespace'),
            'agent_2_namespace': LaunchConfiguration('agent_2_namespace'),
            'agent_1_marker_a': LaunchConfiguration('agent_1_marker_a'),
            'agent_1_marker_b': LaunchConfiguration('agent_1_marker_b'),
            'agent_2_marker_a': LaunchConfiguration('agent_2_marker_a'),
            'agent_2_marker_b': LaunchConfiguration('agent_2_marker_b'),
        }],
    )
    return LaunchDescription([
        DeclareLaunchArgument('udp_ip', default_value='192.168.0.100',
                              description='Projector computer running receiver.py.'),
        DeclareLaunchArgument('agent_1_namespace', default_value='HWTB3_5'),
        DeclareLaunchArgument('agent_2_namespace', default_value='HWTB3_3'),
        DeclareLaunchArgument('agent_1_marker_a', default_value='21'),
        DeclareLaunchArgument('agent_1_marker_b', default_value='20'),
        DeclareLaunchArgument('agent_2_marker_a', default_value='9'),
        DeclareLaunchArgument('agent_2_marker_b', default_value='8'),
        controller,
    ])
