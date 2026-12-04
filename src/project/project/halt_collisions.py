import rclpy
from rclpy.node import Node

# importing interfaces for cmd_vel and bumper_contact 
from geometry_msgs.msg import TwistStamped
from irobot_create_msgs.msg import HazardDetectionVector

class HaltCollisionNode(Node):
    def __init__(self):
        # Initialize node 
        super().__init__('halt_collisions')

        # subscriber setup (bumper_contact)
        self.bump_sub = self.create_subscription(
                HazardDetectionVector, '/hazard_detection', 
                self.bump_callback, 10)

        # publisher setup (cmd_vel)
        self.cmd_pub = self.create_publisher(TwistStamped, '/halt_collision', 10)
       
        # timer setup
        timer_period = 0.05  # seconds
        self.timer = self.create_timer(timer_period, self.timer_callback)
        
        # State var for detecting collisions
        self.timeout = 0

        self.angular_vel = 0.5
        
        self.get_logger().info("Halt Collisions Node has been started.")

    def bump_callback(self, msg):
        """
        This is called each time bumper_contact sends a message 
        """
        for det in msg.detections:
            if det.type == 1: # BUMPED
                self.timeout = 35
                self.get_logger().warn("Collisions! ~>.<~")

        # if msg.contacts:
            # self.timeout = 5

    def timer_callback(self):
        """
        This checks if collisions are detected and if so, stops the robot
        """
        
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        
        # Stop forever
        if self.timeout:
            # setup cmd based on TwistStamped interface

            msg.twist.linear.x = 0.0
            msg.twist.angular.z = self.angular_vel # Turn aggressively TODO FIX
            self.cmd_pub.publish(msg)
            self.timeout -= 1

            # publish cmd
            self.cmd_pub.publish(msg)
 


def main(args=None):
    # Initialize the rclpy
    rclpy.init(args=args)

    # Create the node
    halt_node = HaltCollisionNode()

    try:
        # Spin the node so callbacks can be processed
        rclpy.spin(halt_node)
    except KeyboardInterrupt:
        pass
    finally:
        halt_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
