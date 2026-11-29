from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('image_topic', default_value='/image_raw/compressed'),
        DeclareLaunchArgument('model_path', default_value='',
                              description='empty = model installed with the package'),
        DeclareLaunchArgument('max_rate', default_value='5.0'),
        DeclareLaunchArgument('vote_window', default_value='10'),

        Node(
            package='loki_sign_classifier',
            executable='classify_sign',
            name='classify_sign',
            output='screen',
            parameters=[{
                'image_topic': LaunchConfiguration('image_topic'),
                'model_path': LaunchConfiguration('model_path'),
                'max_rate': LaunchConfiguration('max_rate'),
                'vote_window': LaunchConfiguration('vote_window'),
            }],
        ),
    ])
