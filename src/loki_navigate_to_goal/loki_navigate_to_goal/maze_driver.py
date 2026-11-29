import math

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.task import Future
from std_msgs.msg import Bool, Empty, Int32

from loki_navigate_to_goal.geometry import wrap_angle, yaw_from_quaternion

# Sign labels published by loki_sign_classifier on /sign_label.
EMPTY_WALL, LEFT, RIGHT, DO_NOT_ENTER, STOP, GOAL = range(6)
SIGN_NAMES = ['empty wall', 'left', 'right', 'do not enter', 'stop', 'goal']

CONTROL_PERIOD = 0.05  # s
STALE = 1.0  # s; pose / free-space / sign data older than this is not trusted

DRIVE, WAIT, TURN, DONE = 'drive', 'wait', 'turn', 'done'


class MazeDriver(Node):
    """
    Follow the maze signs: drive forward until the front is blocked, then turn as the sign says.

    States:
      drive  forward at max_linear, with a P controller holding the current heading, until
             /free_space/front is false
      wait   stopped for sign_wait seconds so /sign_label's vote fills with frames of the
             sign, then pick the turn: left +90, right -90, do not enter / stop 180,
             goal -> done, empty wall (no votes) -> empty_wall_turn degrees (right 90)
      turn   P controller on yaw to the new heading; /free_space is ignored here. When the
             turn is done, /sign_reset clears the classifier's votes, so the next wall is
             read only from frames taken after this turn
      done   goal sign with the front blocked: stop, publish true on /maze_done (which
             also stops loki_sign_classifier), and exit
    Headings are kept as start heading + the sum of commanded turns, so turn errors do not
    accumulate. Publishes Twist on /cmd_vel; stops if the pose goes stale.
    """

    def __init__(self):
        super().__init__('maze_driver')
        pose_topic = self.declare_parameter('pose_topic', '/vlio_odom').value
        self.max_linear = self.declare_parameter('max_linear', 0.2).value  # m/s
        self.max_angular = self.declare_parameter('max_angular', 1.0).value  # rad/s
        self.kp_angular = self.declare_parameter('kp_angular', 1.5).value  # rad/s per rad
        self.turn_tolerance = math.radians(
            self.declare_parameter('turn_tolerance', 2.0).value)  # parameter in degrees
        self.sign_wait = self.declare_parameter('sign_wait', 2.0).value  # s
        self.empty_wall_turn = math.radians(
            self.declare_parameter('empty_wall_turn', -90.0).value)  # degrees, - = right

        self.yaw = None
        self.pose_time = None
        self.front = None
        self.front_time = None
        self.sign = None
        self.sign_time = None

        self.state = DRIVE
        self.heading = None  # heading to hold while driving / reach while turning
        self.wait_until = None
        self.turn_remaining = None  # rad still to turn, tracked from yaw increments
        self.turn_last_yaw = None
        self.turn_end = None  # front readings from before this time are ignored

        self.create_subscription(
            Odometry, pose_topic, self.pose_callback, qos_profile_sensor_data)
        self.create_subscription(Bool, '/free_space/front', self.front_callback, 10)
        self.create_subscription(Int32, '/sign_label', self.sign_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        # Transient local: a subscriber that (re)connects late still gets the message.
        self.done_pub = self.create_publisher(
            Bool, '/maze_done', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.reset_pub = self.create_publisher(Empty, '/sign_reset', 10)
        self.done = Future()
        self.create_timer(CONTROL_PERIOD, self.control)
        self.get_logger().info(
            f'Maze driver on {pose_topic}: up to {self.max_linear:g} m/s, '
            f'turn P gain {self.kp_angular:g}')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def pose_callback(self, msg):
        self.yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        self.pose_time = self.now()
        if self.heading is None:
            self.heading = self.yaw

    def front_callback(self, msg):
        self.front, self.front_time = msg.data, self.now()

    def sign_callback(self, msg):
        self.sign, self.sign_time = msg.data, self.now()

    def control(self):
        now = self.now()
        if self.pose_time is None or now - self.pose_time > STALE:
            self.get_logger().warn('No recent pose; stopped', throttle_duration_sec=2.0)
            self.publish(0.0, 0.0)
            return

        if self.state == DRIVE:
            fresh = (self.front_time is not None and now - self.front_time <= STALE
                     and (self.turn_end is None or self.front_time > self.turn_end))
            if not fresh:
                self.get_logger().warn('No recent /free_space/front; stopped',
                                       throttle_duration_sec=2.0)
                self.publish(0.0, 0.0)
            elif not self.front:
                self.publish(0.0, 0.0)
                self.state, self.wait_until = WAIT, now + self.sign_wait
                self.get_logger().info('Front blocked; reading the sign')
            else:
                error = wrap_angle(self.heading - self.yaw)
                self.publish(self.max_linear, self.angular_p(error))

        elif self.state == WAIT:
            self.publish(0.0, 0.0)
            if now >= self.wait_until:
                self.decide(now)

        elif self.state == TURN:
            # Follow the yaw increments so a 180 deg turn keeps one direction.
            self.turn_remaining -= wrap_angle(self.yaw - self.turn_last_yaw)
            self.turn_last_yaw = self.yaw
            if abs(self.turn_remaining) < self.turn_tolerance:
                self.publish(0.0, 0.0)
                self.state, self.turn_end = DRIVE, now
                self.reset_pub.publish(Empty())
                self.get_logger().info('Turn done; cleared the sign votes; driving')
            else:
                self.publish(0.0, self.angular_p(self.turn_remaining))

        else:  # DONE
            self.publish(0.0, 0.0)

    def decide(self, now):
        if self.sign is None or now - self.sign_time > STALE:
            self.get_logger().warn('No recent /sign_label; waiting for the classifier',
                                   throttle_duration_sec=2.0)
            return
        name = SIGN_NAMES[self.sign] if 0 <= self.sign < len(SIGN_NAMES) else str(self.sign)
        if self.sign == GOAL:
            self.state = DONE
            self.publish(0.0, 0.0)
            self.done_pub.publish(Bool(data=True))
            self.get_logger().info('Sign: goal. Goal reached; stopping the driver and classifier.')
            self.done.set_result(True)
            return
        turn = {LEFT: math.pi / 2, RIGHT: -math.pi / 2, DO_NOT_ENTER: math.pi,
                STOP: math.pi}.get(self.sign, self.empty_wall_turn)
        self.heading = wrap_angle(self.heading + turn)
        # Remaining turn to the new heading (this also corrects drift from earlier turns),
        # keeping the commanded direction when it is a U-turn.
        remaining = wrap_angle(self.heading - self.yaw)
        if abs(remaining) > 0.75 * math.pi:
            remaining = math.copysign(abs(remaining), turn)
        self.state, self.turn_remaining, self.turn_last_yaw = TURN, remaining, self.yaw
        self.get_logger().info(f'Sign: {name}; turning {math.degrees(turn):+.0f} deg')

    def angular_p(self, error):
        return max(-self.max_angular, min(self.max_angular, self.kp_angular * error))

    def publish(self, linear, angular):
        cmd = Twist()
        cmd.linear.x = float(min(linear, self.max_linear))
        cmd.angular.z = float(angular)
        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = MazeDriver()
    try:
        rclpy.spin_until_future_complete(node, node.done)
        # Keep the node up briefly so /maze_done and the stop command get delivered.
        end = node.now() + 1.0
        while node.now() < end:
            node.publish(0.0, 0.0)
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.publish(0.0, 0.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
