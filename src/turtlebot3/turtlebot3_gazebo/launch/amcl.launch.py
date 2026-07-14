import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    # Path to your AMCL parameters file
    amcl_params_file = os.path.join(
        get_package_share_directory('turtlebot3_gazebo'), # Replace 'my_robot_nav'
        'config',
        'amcl_params.yaml'
    )

    # Declare arguments for initial pose (useful for adjusting from command line)
    initial_pose_x = DeclareLaunchArgument('initial_pose_x', default_value='-2.0')
    initial_pose_y = DeclareLaunchArgument('initial_pose_y', default_value='-0.5')
    initial_pose_yaw = DeclareLaunchArgument('initial_pose_yaw', default_value='0.0')

    return LaunchDescription([
        initial_pose_x,
        initial_pose_y,
        initial_pose_yaw,

        Node(
            package='nav2_amcl',
            executable='amcl',
            name='amcl',
            output='screen',
            parameters=[
                amcl_params_file,
                {'odom_frame_id': '/TB3_1/odom'},
                {'base_frame_id': '/TB3_1/base_footprint'},
                {'global_frame_id': 'map'},
                {'initial_pose.x': LaunchConfiguration('initial_pose_x')},
                {'initial_pose.y': LaunchConfiguration('initial_pose_y')},
                {'initial_pose.yaw': LaunchConfiguration('initial_pose_yaw')},
            ],
            remappings=[
                ('/map', '/map'), # AMCL needs to read the global map
                ('/scan', '/TB3_1/scan'), # Assumes robot publishes scan to /scan
                # If your odometry topic is not /odom, remap it here:
                ('/odom', '/TB3_1/odom'),
            ]
        ),
        Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager_amcl',
            output='screen',
            parameters=[{'autostart': True},
                        {'node_names': ['amcl']}]
        )
    ])