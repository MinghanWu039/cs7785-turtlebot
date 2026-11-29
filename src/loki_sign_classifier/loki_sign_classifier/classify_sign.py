from collections import Counter, deque
import os
import time

from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.task import Future
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool, Empty, Int32

from loki_sign_classifier import sift_svm


# Class index -> meaning (lab 6 handout).
EMPTY_WALL = 0
LEFT = 1
RIGHT = 2
DO_NOT_ENTER = 3
STOP = 4
GOAL = 5
LABEL_NAMES = {
    EMPTY_WALL: 'empty wall',
    LEFT: 'left',
    RIGHT: 'right',
    DO_NOT_ENTER: 'do not enter',
    STOP: 'stop',
    GOAL: 'goal',
}


def default_model_path():
    return os.path.join(
        get_package_share_directory('loki_sign_classifier'), 'models', 'sift_svm_model.pkl')


class ClassifySign(Node):
    """
    Classify the wall sign in front of the robot from camera images.

    Subscribes to a sensor_msgs/CompressedImage topic, runs the SIFT +
    bag-of-visual-words + RBF-SVM classifier on each frame (throttled to
    max_rate Hz, stale frames dropped), and publishes std_msgs/Int32:
      /sign_label_raw  per-frame prediction
      /sign_label      majority vote over the last vote_window sign predictions
    Empty-wall predictions are never votes: they leave the current votes as they are, so
    /sign_label keeps the last sign seen (it is 0 only before any sign has been seen).
    Labels: 0 empty wall, 1 left, 2 right, 3 do not enter, 4 stop, 5 goal.
    /sign_reset (std_msgs/Empty, sent by maze_driver after each turn) clears the votes.
    Exits when maze_driver publishes true on /maze_done (goal reached).
    """

    def __init__(self):
        super().__init__('classify_sign')
        image_topic = self.declare_parameter('image_topic', '/image_raw/compressed').value
        model_path = self.declare_parameter('model_path', '').value or default_model_path()
        self.max_rate = float(self.declare_parameter('max_rate', 5.0).value)  # Hz, 0 = unlimited
        vote_window = int(self.declare_parameter('vote_window', 10).value)

        self.model = sift_svm.load_model(model_path)
        self.get_logger().info(f'Loaded sign classifier from {model_path}')

        self.votes = deque(maxlen=max(vote_window, 1))
        self.last_run = 0.0

        self.raw_pub = self.create_publisher(Int32, '/sign_label_raw', 10)
        self.label_pub = self.create_publisher(Int32, '/sign_label', 10)
        self.image_sub = self.create_subscription(
            CompressedImage, image_topic, self.image_callback, qos_profile_sensor_data)
        self.create_subscription(Empty, '/sign_reset', self.reset_callback, 10)
        # Transient local, matching maze_driver, so the message is not missed.
        self.done = Future()
        self.create_subscription(
            Bool, '/maze_done', self.done_callback,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def reset_callback(self, msg):
        self.votes.clear()
        self.label_pub.publish(Int32(data=EMPTY_WALL))
        self.get_logger().info('Votes cleared (/sign_reset)')

    def done_callback(self, msg):
        if msg.data and not self.done.done():
            self.get_logger().info('Goal reached (/maze_done); stopping the classifier')
            self.done.set_result(True)

    def image_callback(self, msg):
        now = time.monotonic()
        if self.max_rate > 0 and now - self.last_run < 1.0 / self.max_rate:
            return
        self.last_run = now

        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            self.get_logger().warn('Could not decode compressed image')
            return

        raw = sift_svm.predict(self.model, frame)
        if raw != EMPTY_WALL:
            self.votes.append(raw)
        if self.votes:
            label, count = Counter(self.votes).most_common(1)[0]
        else:
            label, count = EMPTY_WALL, 0

        self.raw_pub.publish(Int32(data=raw))
        self.label_pub.publish(Int32(data=label))
        self.get_logger().info(
            f'Sign: {label} ({LABEL_NAMES[label]}), {count}/{len(self.votes)} votes; '
            f'this frame: {raw} ({LABEL_NAMES[raw]})')


def main(args=None):
    rclpy.init(args=args)
    node = ClassifySign()
    try:
        rclpy.spin_until_future_complete(node, node.done)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
