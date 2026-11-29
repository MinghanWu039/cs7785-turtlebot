from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('icp', default_value='true'),
        DeclareLaunchArgument('window_keyframes', default_value='10'),
        DeclareLaunchArgument('radius', default_value='0.10'),
        DeclareLaunchArgument('threshold', default_value='0.01'),

        # /vlio_odom pose + /local_map: the last window_keyframes keyframe scans.
        Node(
            package='loki_navigate_to_goal',
            executable='vlio_node',
            name='vlio_node',
            output='screen',
            parameters=[{
                'use_icp': LaunchConfiguration('icp'),
                'window_keyframes': LaunchConfiguration('window_keyframes'),
            }],
        ),
        # /free_space/{front,back,left,right} (std_msgs/Bool).
        Node(
            package='loki_navigate_to_goal',
            executable='free_space',
            name='free_space',
            output='screen',
            parameters=[{
                'radius': LaunchConfiguration('radius'),
                'threshold': LaunchConfiguration('threshold'),
            }],
        ),
    ])
