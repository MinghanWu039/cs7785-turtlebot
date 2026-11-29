import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # vlio_node (/vlio_odom, /local_map) + free_space (/free_space/*).
    local_map = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(
        get_package_share_directory('loki_navigate_to_goal'), 'launch', 'local_map.launch.py')))

    # Needs /sign_label from loki_sign_classifier (classify_sign.launch.py), run separately.
    maze_driver = Node(
        package='loki_navigate_to_goal',
        executable='maze_driver',
        name='maze_driver',
        output='screen',
        parameters=[{
            'max_linear': LaunchConfiguration('max_linear'),
            'sign_wait': LaunchConfiguration('sign_wait'),
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument('max_linear', default_value='0.2'),
        DeclareLaunchArgument('sign_wait', default_value='2.0'),
        local_map,
        maze_driver,
    ])
