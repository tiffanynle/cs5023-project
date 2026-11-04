import math
import random

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node


class MoveForwardNode(Node):
    def __init__(self):
        super().__init__("move_forward")

        self.publisher = self.create_publisher(TwistStamped, "/forward", 10)

        timer_period = 0.1 # seconds
        self.timer = self.create_timer(timer_period, self.forward_callback)

        self.get_logger().info("Move forward node has started")

    def forward_callback(self):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"

        msg.twist.linear.x = 0.25 # NOTE: should this be changed?
        msg.twist.angular.z = 0.0

        self.publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)

    node = MoveForwardNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
