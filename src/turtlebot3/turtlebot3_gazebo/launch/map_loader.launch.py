import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    # Declare a launch argument for the map file path
    map_file_arg = DeclareLaunchArgument(
        'map_file',
        default_value=os.path.join(
            get_package_share_directory('turtlebot3_gazebo'), # Replace 'my_robot_nav' with your package name
            'maps',
            'map_1.yaml' # Your map YAML file name
        ),
        description='Full path to the map YAML file'
    )

    return LaunchDescription([
        map_file_arg, # Add the argument to the launch description

        Node(
            package='nav2_map_server',
            executable='map_server',
            name='map_server',
            output='screen',
            parameters=[{'yaml_filename': LaunchConfiguration('map_file')}],
        ),
        Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager_map_server',
            output='screen',
            parameters=[{'autostart': True},
                        {'node_names': ['map_server']}]
        )
    ])