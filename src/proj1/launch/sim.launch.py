from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_path = FindPackageShare("proj1")

    return LaunchDescription(
        [
            # Enable SLAM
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
            # setup halt collisions node
            Node(
                package='proj1',
                executable='halt_node',
                name='halt_collisions',
                output='screen',
                parameters=[{'use_sim_time': False}]
            ),
            # setup avoid node
            Node(
                package='proj1',
                executable='avoid_node',
                name='avoid_sym',
                output='screen',
                parameters=[{'use_sim_time': False}]
            ),
            Node(
                package="proj1",
                executable="random_turn_node",
                name="random_turn",
                output="screen",
                parameters=[{"use_sim_time": False}]
            ),
            Node(
                package="proj1",
                executable="move_forward_node",
                name="move_forward",
                output="screen",
                parameters=[{"use_sim_time": False}]
            ),
            Node(
                package="proj1",
                executable="robot_controller_node",
                name="robot_controller",
                output="screen",
                parameters=[{"use_sim_time": False}]
            ),
        ]
    )
