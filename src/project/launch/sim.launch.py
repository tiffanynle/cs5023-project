from launch import LaunchDescription
from launch.actions import GroupAction, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node, SetRemap
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription(
        [
            # Force all launched nodes to be standard CLIENTs, not SUPER_CLIENTs
            SetEnvironmentVariable(name='ROS_SUPER_CLIENT', value='False'),

            # 1. Start SLAM at t = 0.0s
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [
                            FindPackageShare('turtlebot4_navigation'),
                            'launch',
                            'slam.launch.py',
                        ]
                    )
                ),
                launch_arguments={'use_sim_time': 'false'}.items(),
            ),

            # 2. Start Nav2 at t = 6.0s (after SLAM finishes activating)
            TimerAction(
                period=6.0,
                actions=[
                    GroupAction(
                        actions=[
                            SetRemap(src='/cmd_vel', dst='/delib_path'),
                            SetRemap(src='cmd_vel', dst='/delib_path'),
                            IncludeLaunchDescription(
                                PythonLaunchDescriptionSource(
                                    PathJoinSubstitution(
                                        [
                                            FindPackageShare('turtlebot4_navigation'),
                                            'launch',
                                            'nav2.launch.py',
                                        ]
                                    )
                                ),
                                launch_arguments={'use_sim_time': 'false'}.items(),
                            ),
                        ]
                    )
                ],
            ),

            # 3. Start Project Nodes at t = 25.0s
            TimerAction(
                period=25.0,
                actions=[
                    Node(
                        package='project',
                        executable='halt_node',
                        name='halt_collisions',
                        output='screen',
                        parameters=[{'use_sim_time': False}],
                    ),
                    Node(
                        package='project',
                        executable='avoid_node',
                        name='avoid_sym',
                        output='screen',
                        parameters=[{'use_sim_time': False}],
                    ),
                    Node(
                        package='project',
                        executable='robot_controller_node',
                        name='robot_controller',
                        output='screen',
                        parameters=[{'use_sim_time': False}],
                    ),
                    Node(
                        package='project',
                        executable='seen_memory_node',
                        name='seen_memory',
                        output='screen',
                        parameters=[{'use_sim_time': False}],
                    ),
                    Node(
                        package='project',
                        executable='path_planning_node',
                        name='path_planning',
                        output='screen',
                        parameters=[{'use_sim_time': False}],
                    ),
                    Node(
                        package='project',
                        executable='ultralytics_node',
                        name='ultralytics_detection',
                        output='screen',
                        parameters=[{'use_sim_time': False}],
                    ),
                ],
            ),
        ]
    )