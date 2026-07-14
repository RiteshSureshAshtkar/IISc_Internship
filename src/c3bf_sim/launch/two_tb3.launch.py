import os
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    gazebo_ros_dir = get_package_share_directory('gazebo_ros')
    tb3_gazebo_dir = get_package_share_directory('turtlebot3_gazebo')

    # Launch Gazebo (Empty world)
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([gazebo_ros_dir, 'launch', 'gazebo.launch.py'])
        )
    )

    # ==================== Robot 1 ====================
    rsp1 = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher_1',
        namespace='TB3_1',
        parameters=[{
            'robot_description': open(os.path.join(tb3_gazebo_dir, 'urdf', 'turtlebot3_burger.urdf')).read(),
            'use_sim_time': True,
            'frame_prefix': 'TB3_1/'  # <--- FIX: Prevents TF conflicts!
        }],
        output='screen'
    )

    spawn1 = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-database', 'turtlebot3_burger',
            '-entity', 'TB3_1',
            '-robot_namespace', 'TB3_1',
            '-x', '0.60', '-y', '0.60', '-z', '0.01', '-Y', '0.623'
        ],
        output='screen'
    )

    # ==================== Robot 2 ====================
    rsp2 = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher_2',
        namespace='TB3_2',
        parameters=[{
            'robot_description': open(os.path.join(tb3_gazebo_dir, 'urdf', 'turtlebot3_burger.urdf')).read(),
            'use_sim_time': True,
            'frame_prefix': 'TB3_2/'  # <--- FIX: Prevents TF conflicts!
        }],
        output='screen'
    )

    spawn2 = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-database', 'turtlebot3_burger',
            '-entity', 'TB3_2',
            '-robot_namespace', 'TB3_2',
            '-x', '3.80', '-y', '2.90', '-z', '0.01', '-Y', '-2.519'
        ],
        output='screen'
    )

    # The controller waits for both odometry topics as an additional guard.
    # Delaying it lets Gazebo finish creating both namespaced robots first.
    controller = TimerAction(
        period=3.0,
        actions=[Node(
            package='c3bf_sim',
            executable='c3bf_controller',
            name='c3bf_controller',
            output='screen',
            parameters=[{'use_sim_time': True, 'udp_ip': '127.0.0.1'}],
        )],
    )

    return LaunchDescription([
        gazebo,
        rsp1, spawn1,
        rsp2, spawn2,
        controller,
    ])
