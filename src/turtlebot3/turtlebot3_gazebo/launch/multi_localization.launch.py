import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import GroupAction, IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node, PushRosNamespace


def generate_launch_description():
    namespace = 'TB3'
    number_of_robots = 4
    initial_poses = {
        'TB3_1': {'x': -2.0, 'y': -0.5, 'yaw': 0.0},
        'TB3_2': {'x': 0.5, 'y': -2.0, 'yaw': 0.0},
        'TB3_3': {'x': 2.0, 'y': 0.5, 'yaw': 0.0},
        'TB3_4': {'x': -0.5, 'y': 2.0, 'yaw': 0.0},
    }

    pkg_dir = get_package_share_directory('turtlebot3_gazebo')
    map_file_path = os.path.join(pkg_dir, 'maps', 'map_1.yaml')
    amcl_params_file = os.path.join(pkg_dir, 'config', 'amcl_params.yaml')
    rviz_config_file = os.path.join(
        get_package_share_directory('turtlebot3_gazebo'),
        'rviz',
        'multi_tb3_view.rviz'
    )

    # Map Server Node
    map_server_node = Node(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        output='screen',
        parameters=[
            {'yaml_filename': map_file_path},
            {'use_sim_time': True}
        ]
    )

    # Lifecycle Manager for map server
    global_lifecycle_manager = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_map_server',
        output='screen',
        parameters=[
            {'use_sim_time': True},
            {'autostart': True},
            {'node_names': ['map_server']}
        ]
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config_file],
        parameters=[{'use_sim_time': True}]
    )


    amcl_nodes = []
    lifecycle_managers = []

    for i in range(number_of_robots):
        robot_ns = f'{namespace}_{i+1}'
        amcl_node_name = f'amcl'

        amcl_node = GroupAction([
            PushRosNamespace(robot_ns),
            Node(
                package='nav2_amcl',
                executable='amcl',
                name=amcl_node_name,
                output='screen',
                parameters=[
                    amcl_params_file,
                    {
                        'use_sim_time': True,
                        'odom_frame_id': f'{robot_ns}/odom',
                        'base_frame_id': f'{robot_ns}/base_footprint',
                        'global_frame_id': 'map',
                        'initial_pose.x': initial_poses[robot_ns]['x'],
                        'initial_pose.y': initial_poses[robot_ns]['y'],
                        'initial_pose.yaw': initial_poses[robot_ns]['yaw'],
                        'set_initial_pose': True,
                        'always_reset_initial_pose': True
                    }
                ],
                remappings=[
                    ('scan', 'scan'),
                    ('odom', 'odom'),
                    ('tf', '/tf'),
                    ('tf_static', '/tf_static'),
                    ('map', '/map')
                ]
            )
        ])

        lifecycle_manager = GroupAction([
            PushRosNamespace(robot_ns),
            Node(
                package='nav2_lifecycle_manager',
                executable='lifecycle_manager',
                name='lifecycle_manager_amcl',
                output='screen',
                parameters=[
                    {'use_sim_time': True},
                    {'autostart': True},
                    {'node_names': ['amcl']}
                ]
            )
        ])

        amcl_nodes.append(amcl_node)
        lifecycle_managers.append(lifecycle_manager)

    ld = LaunchDescription()

    # Add map server and lifecycle manager
    ld.add_action(map_server_node)
    ld.add_action(global_lifecycle_manager)

    # Add AMCL nodes and lifecycle managers
    for node in amcl_nodes:
        ld.add_action(node)

    for manager in lifecycle_managers:
        ld.add_action(manager)

    ld.add_action(rviz_node)

    return ld
