#!/usr/bin/env python3
#
# Copyright 2019 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Authors: Joep Tool, HyunGyu Kim

import os
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import GroupAction
from launch.actions import IncludeLaunchDescription
from launch.actions import RegisterEventHandler
from launch.actions import TimerAction  # <-- IMPORTED TimerAction
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import PushRosNamespace


def generate_launch_description():
    TURTLEBOT3_MODEL = os.environ['TURTLEBOT3_MODEL']

    # === Agent Positions at rho_2 ≈ 1.0 (t = 34.20 s) ===
    # Agent 0: [2.0000, -2.0000]
    # Agent 1: [1.5000, -2.0000]
    # Agent 2: [1.1026, -1.5566]
    # Agent 3: [2.9782, -2.5088]
    # Agent 4: [3.2065, -3.0482]
    # =========================================================

    number_of_robots = 9
    namespace = 'TB3'

    # 14-robot initial LDAG placement — n=14, k=3, n_l=2
    # T1: L1=1, depth-2={3,4,5}, depth-3={6,7,8}
    # T2: L2=2, depth-2={9,10,11}, depth-3={12,13,14}
    # Depth-2 T1 agents: dist to L2 > lambda_2=2.85m  (all ~3.0-3.1m)
    # Depth-2 T2 agents: dist to L1 > lambda_2=2.85m  (all ~3.0-3.2m)
    # Depth-3 cond.2 agents (6,7,12,13): placed criss-cross (T1 d3 in right half,
    #   T2 d3 in left half) so 2nd parent is outside lambda_s2=2.173m at initial pos.
    #   6->4: 2.35m, 7->5: 2.29m, 12->10: 2.24m, 13->11: 2.38m — all > 2.173m
    # Depth-3 cond.3 agents (8,14): lambda=4.327m, 2nd parent always in range in this arena
    # Arena: x∈[0.38,4.07], y∈[0.52,3.04]  min inter-agent spacing: 0.37m
    # All x-positions mirrored from the naive layout so that leaders start near
    # their splay-side (L1 splay~[3.0,2.3] -> start right; L2 splay~[1.45,1.23]
    # -> start left). Depth-3 agents still criss-cross (T1 d3 left, T2 d3 right).
    # Cond.2 second parents remain > 2.173m away. Min inter-agent spacing: 0.37m.
    pose = [
        [3.90, 1.78],   # 1  — L1 (leader, T1) — splay ~[3.0,2.3], no criss-cross
        # [0.45, 1.78],   # 2  — L2 (leader, T2) — splay ~[1.45,1.23], no criss-cross
        # [3.35, 0.65],   # 3  — depth-2, T1
        [3.0, 2.4],   # 4  — depth-2, T1
        [2.55, 2.90],   # 5  — depth-2, T1
        [1.45, 1.2],   # 6  — depth-3, T1, criss-cross (2nd parent=4, out of range)
        [2.85, 1.70],   # 7  — depth-3, T1, criss-cross (2nd parent=5, out of range)
        # [2.45, 3.00],   # 8  — depth-3, T1, middle-top  (cond.3: 2nd parent=9)
        [0.95, 2.90],   # 9  — depth-2, T2
        # [0.90, 1.45],   # 10 — depth-2, T2
        [0.95, 0.65],   # 11 — depth-2, T2
        # [1.75, 2.90],   # 12 — depth-3, T2, criss-cross (2nd parent=10, out of range)
        [2.45, 1.90],   # 13 — depth-3, T2, criss-cross (2nd parent=11, out of range)
        [1.7, 1.75],   # 14 — depth-3, T2, middle-top  (cond.3: 2nd parent=3)
    ]
    model_folder = 'turtlebot3_' + TURTLEBOT3_MODEL
    urdf_path = os.path.join(
        get_package_share_directory('turtlebot3_gazebo'),
        'models',
        model_folder,
        'model.sdf'
    )
    save_path = os.path.join(
        get_package_share_directory('turtlebot3_gazebo'),
        'models',
        model_folder,
        'tmp'
    )
    launch_file_dir = os.path.join(get_package_share_directory('turtlebot3_gazebo'), 'launch')
    pkg_gazebo_ros = get_package_share_directory('gazebo_ros')

    use_sim_time = LaunchConfiguration('use_sim_time', default='false')

    world = os.path.join(
        get_package_share_directory('turtlebot3_gazebo'),
        'worlds',
        'empty_world.world'
    )

    gzserver_cmd = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, 'launch', 'gzserver.launch.py')
        ),
        launch_arguments={'world': world}.items()
    )

    gzclient_cmd = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, 'launch', 'gzclient.launch.py')
        )
    )

    robot_state_publisher_cmd_list = []

    for count in range(number_of_robots):
        robot_state_publisher_cmd_list.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(launch_file_dir, 'robot_state_publisher.launch.py')
                ),
                launch_arguments={
                    'use_sim_time': use_sim_time,
                    'frame_prefix': f'{namespace}_{count+1}'
                    }.items()
            )
        )

    spawn_turtlebot_cmd_list = []

    for count in range(number_of_robots):
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        for odom_frame_tag in root.iter('odometry_frame'):
            odom_frame_tag.text = f'{namespace}_{count+1}/odom'
        for base_frame_tag in root.iter('robot_base_frame'):
            base_frame_tag.text = f'{namespace}_{count+1}/base_footprint'
        for scan_frame_tag in root.iter('frame_name'):
            scan_frame_tag.text = f'{namespace}_{count+1}/base_scan'
        urdf_modified = ET.tostring(tree.getroot(), encoding='unicode')
        urdf_modified = '<?xml version="1.0" ?>\n'+urdf_modified
        with open(f'{save_path}{count+1}.sdf', 'w') as file:
            file.write(urdf_modified)

        spawn_turtlebot_cmd_list.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(launch_file_dir, 'multi_spawn_turtlebot3.launch.py')
                ),
                launch_arguments={
                        'x_pose': str(pose[count][0]),
                        'y_pose': str(pose[count][1]),
                        'robot_name': f'{TURTLEBOT3_MODEL}_{count+1}',
                        'namespace': f'{namespace}_{count+1}',
                        'sdf_path': f'{save_path}{count+1}.sdf'
                }.items()
            )
        )

    ld = LaunchDescription()
    
    # Add the commands to the launch description
    ld.add_action(gzserver_cmd)
    ld.add_action(gzclient_cmd)
    ld.add_action(RegisterEventHandler(
        OnShutdown(
            on_shutdown=lambda event,
            context: [os.remove(f'{save_path}{count+1}.sdf') for count in range(number_of_robots)]
        )
    ))
    
    # --- MODIFIED LOOP WITH TIMER ACTION ---
    for count, spawn_turtlebot_cmd in enumerate(spawn_turtlebot_cmd_list, start=1):
        
        # Group the specific robot's publisher and spawn commands
        robot_group = GroupAction([
            PushRosNamespace(f'{namespace}_{count}'),
            robot_state_publisher_cmd_list[count-1],
            spawn_turtlebot_cmd
        ])
        
        # Wrap the group in a TimerAction
        # Agent 1 spawns at 0.5s, Agent 2 at 1.0s, Agent 12 at 6.0s
        staggered_spawn = TimerAction(
            period=0.5 * count,
            actions=[robot_group]
        )
        
        ld.add_action(staggered_spawn)

    return ld