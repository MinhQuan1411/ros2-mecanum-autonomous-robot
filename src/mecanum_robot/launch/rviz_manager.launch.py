"""ADR-157: mở RViz 2D (rviz_mode_manager) theo yêu cầu khi --lite/--nav-ai không tự mở RViz."""
from launch import LaunchDescription
from launch_ros.actions import Node

from mecanum_robot.graphics import stable_graphics_actions


def generate_launch_description():
    return LaunchDescription([
        *stable_graphics_actions(),
        Node(
            package="mecanum_robot",
            executable="rviz_mode_manager",
            name="rviz_mode_manager",
            respawn=True,
            respawn_delay=1.0,
            output="screen",
        ),
    ])
