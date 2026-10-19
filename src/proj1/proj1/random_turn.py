import math
import random

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node


class RandomTurnNode(Node):
    def __init__(self):
        super().__init__("random_turn")

        self.subscription = self.create_subscription(
            Odometry, "/odom", self.odom_callback, 10
        )

        self.publisher = self.create_publisher(TwistStamped, "/random_turn", 10)

        # store previous pose
        self.prev_pose = None

        # store distance travelled
        self.distance = 0.0

        self.get_logger().info("Random turn node has started")

    # TODO: review, not sure if logic is correct
    def odom_callback(self, msg):
        # extract position
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        if self.prev_pose is None:
            self.prev_pose = msg.pose.pose

        # extract quaternion for robot orientation
        q = msg.pose.pose.orientation

        # compute displacement
        dx = x - self.prev_pose.position.x
        dy = y - self.prev_pose.position.y
        # NOTE: we compute yaw as it is probably the case
        # that the robot will not be moving in a straight line forward
        # (but we still need to compute *forward* movement)
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y**2 + q.z**2)
        )

        # compute actual distance ("forward displacement")
        forward_step = dx * math.cos(yaw) + dy * math.sin(yaw)

        self.distance += forward_step

        # if travelled 1ft ~= 0.3048m
        if self.distance >= 2:
            self.rotate_callback()

            # reset previous metrics
            self.distance = 0.0
            self.prev_pose = None

    # TODO: we may want to wait for this to finish executing...?
    def rotate_callback(self):
        max_turn_angle = 15

        # randomly sample +/- 15 degrees
        turn_angle = random.uniform(-max_turn_angle, max_turn_angle)
        turn_angle_rad = math.radians(turn_angle)

        # TODO: revise, this is probably not a good approach
        # may want to do something with quarternions

        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"

        msg.twist.linear.x = 0.5 # NOTE: should this be changed?
        msg.twist.angular.z = turn_angle_rad / 0.001

        self.publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)

    node = RandomTurnNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
