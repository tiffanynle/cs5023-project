from launch import LaunchDescription
from launch.actions import GroupAction, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node, SetRemap
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    pkg_path = FindPackageShare("project")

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

            # Enable Nav2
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
            ),

            TimerAction(
                period=5.0,
                actions=[
                    Node(package='project', executable='halt_node', name='halt_collisions', output='screen', parameters=[{'use_sim_time': False}]),
                    Node(package='project', executable='avoid_node', name='avoid_sym', output='screen', parameters=[{'use_sim_time': False}]),
                    Node(package='project', executable='seen_memory_node', name='seen_memory', output='screen', parameters=[{'use_sim_time': False}]),
                    Node(package='project', executable='path_planning_node', name='path_planning', output='screen', parameters=[{'use_sim_time': False}]),
                    Node(package='project', executable='robot_controller_node', name='robot_controller', output='screen', parameters=[{'use_sim_time': False}]),
                ]
            ),
            # setup halt collisions node
            Node(
                package='project',
                executable='halt_node',
                name='halt_collisions',
                output='screen',
                parameters=[{'use_sim_time': False}]
            ),
            # # setup avoid node
            Node(
                package='project',
                executable='avoid_node',
                name='avoid_sym',
                output='screen',
                parameters=[{'use_sim_time': False}]
            ),
            Node(
                package="project",
                executable="seen_memory_node",
                name="seen_memory",
                output="screen",
                parameters=[{"use_sim_time": False}] 
            ),
            Node(
                package="project",
                executable="path_planning_node",
                name="path_planning",
                output="screen",
                parameters=[{"use_sim_time": False}] 
            ),
            Node(
                package="project",
                executable="robot_controller_node",
                name="robot_controller",
                output="screen",
                parameters=[{"use_sim_time": False}]
            ),
             Node(
                package="project",
                executable="ultralytics_node",
                name="ultralytics_detection",
                output="screen",
                parameters=[{"use_sim_time": False}]
            ),
        ]
    )
