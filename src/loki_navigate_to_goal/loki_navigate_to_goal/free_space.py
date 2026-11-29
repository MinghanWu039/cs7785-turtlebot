import math

from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool

from loki_navigate_to_goal.geometry import cloud_to_points, inverse, transform, yaw_from_quaternion

# Each direction is a 90 deg sector centred on this bearing (robot frame, +x forward, +y left).
DIRECTIONS = {'front': 0.0, 'left': math.pi / 2, 'back': math.pi, 'right': -math.pi / 2}


def free_directions(points, radius, threshold):
    """
    For points in the robot frame, return {direction: free}.

    A direction's sector holds the points whose bearing is within 45 deg of it. With p the
    distance of a point from the robot centre, the sector is free when
    mean(max(radius - p, 0)) < threshold. A sector without points is free.
    """
    bearing = np.arctan2(points[:, 1], points[:, 0])
    penetration = np.maximum(radius - np.hypot(points[:, 0], points[:, 1]), 0.0)
    free = {}
    for name, centre in DIRECTIONS.items():
        offset = np.abs(np.arctan2(np.sin(bearing - centre), np.cos(bearing - centre)))
        # Bearings exactly on a sector edge (45 deg) count toward both neighbours.
        in_sector = offset <= math.pi / 4
        score = penetration[in_sector].mean() if in_sector.any() else 0.0
        free[name] = bool(score < threshold)
    return free


class FreeSpace(Node):
    """
    Report whether the space in front, behind, left and right of the robot is free.

    Keeps the latest sliding-window local map from vlio_node (/local_map, odom frame) and,
    on every /vlio_odom pose, moves the map into the robot frame and publishes one
    std_msgs/Bool per direction on /free_space/{front,back,left,right}.
    """

    def __init__(self):
        super().__init__('free_space')
        map_topic = self.declare_parameter('map_topic', '/local_map').value
        pose_topic = self.declare_parameter('pose_topic', '/vlio_odom').value
        self.radius = self.declare_parameter('radius', 0.10).value  # m
        self.threshold = self.declare_parameter('threshold', 0.01).value  # m

        self.map_points = None  # N x 2, odom frame
        self.last_free = None

        # Transient local to receive vlio_node's latched map even when started after it.
        self.create_subscription(
            PointCloud2, map_topic, self.map_callback,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(
            Odometry, pose_topic, self.pose_callback, qos_profile_sensor_data)
        self.pubs = {name: self.create_publisher(Bool, f'/free_space/{name}', 10)
                     for name in DIRECTIONS}
        self.get_logger().info(
            f'{map_topic} + {pose_topic} -> /free_space/*: free when '
            f'mean(max({self.radius:g} - p, 0)) < {self.threshold:g} m')

    def map_callback(self, msg):
        self.map_points = cloud_to_points(msg)

    def pose_callback(self, msg):
        if self.map_points is None:
            return
        p = msg.pose.pose
        pose = (p.position.x, p.position.y, yaw_from_quaternion(p.orientation))
        free = free_directions(
            transform(inverse(pose), self.map_points), self.radius, self.threshold)
        for name, value in free.items():
            self.pubs[name].publish(Bool(data=value))
        if free != self.last_free:
            self.get_logger().info(
                'free: ' + ' '.join(f'{n}={"Y" if v else "n"}' for n, v in free.items()))
            self.last_free = free


def main(args=None):
    rclpy.init(args=args)
    node = FreeSpace()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
