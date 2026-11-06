import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped

from sensor_msgs.msg import LaserScan

CONE_RANGE_DEG = 30
ESCAPE_TIME = 35
AVOID_TIME = 20
ESCAPE_RANGE = 0.5
SYM_THRESHOLD = 0.05


class AvoidSym(Node):
    def __init__(self):
        # Initialize node 
        super().__init__('avoid_sym')

        # subscriber setup (scan)
        self.scan_sub = self.create_subscription(
                LaserScan, '/scan', 
                self.scan_callback, 10)

        # publisher setup (cmd_vel)
        self.cmd_pub = self.create_publisher(TwistStamped, '/obj_sensor', 10)
       
        # timer setup
        timer_period = 0.05  # seconds
        self.timer = self.create_timer(timer_period, self.timer_callback)
        
        # State var for detecting collisions
        self.escape_timeout = 0
        self.avoid_timeout = 0

        self.angular_vel = 0.0

        self.front_left_dist = float('inf')
        self.front_right_dist = float('inf')
        self.get_logger().info("Avoid Symmetry Node has been started.")

    def scan_callback(self, msg):
        """
        Extract the distance to the closest object in front of turtlebot
        """
        # receive ranges
        num_ranges = len(msg.ranges)

        # find the idx in the front of the turtlebot
        front_idx = num_ranges // 4

        # convert to degrees
        deg_idx = num_ranges / 360.0
        cone_idx = int(CONE_RANGE_DEG * deg_idx)


        # filter to ranges specified (-15 deg to 15 deg relative to front)
        left_cone = [r for r in msg.ranges[front_idx : front_idx + cone_idx] if 0.1 < r < 10.0]
        right_cone = [r for r in msg.ranges[front_idx - cone_idx : front_idx] if 0.1 < r < 10.0]

        # Find the closest points
        self.front_left_dist = min(left_cone) if left_cone else float('inf')
        self.front_right_dist = min(right_cone) if right_cone else float('inf')
        
        # self.get_logger().info(f"left: {self.front_left_dist} \nright: {self.front_right_dist}")

    def timer_callback(self):
        """
        This checks if symmetric object exist, if so then turns around
        """
        
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'

        # escape action
        if self.escape_timeout > 0:
            msg.twist.linear.x = 0.0
            msg.twist.angular.z = self.angular_vel # Turn aggressively
            self.get_logger().info(f"Escape Timeout: {self.escape_timeout} \\>.</")

            self.cmd_pub.publish(msg)
            self.escape_timeout -= 1
            return

        # avoid action
        elif self.avoid_timeout > 0:
            msg.twist.linear.x = 0.0
            msg.twist.angular.z = self.angular_vel # Turn aggressively
            self.get_logger().info(f"Timeout: {self.avoid_timeout=} \\>.</")
            self.cmd_pub.publish(msg)
            self.avoid_timeout -= 1
            return
        
        # Check if both sides detect an obstacle within range
        if self.front_left_dist < ESCAPE_RANGE and self.front_right_dist < ESCAPE_RANGE:
            # Check symmetry
            if abs(self.front_left_dist - self.front_right_dist) < SYM_THRESHOLD:
                # Rotate approximately 180 degrees
                self.get_logger().info("Symmetric Obstacle! Executing Escape \\>.</")
                self.escape_timeout = ESCAPE_TIME 
                self.angular_vel = 1.0
                return
            else:
                self.get_logger().info("Asymmetric Obstacle! Executing avoid \\>.</")
                self.avoid_timeout = AVOID_TIME 
                if self.front_left_dist < self.front_right_dist:
                    self.angular_vel = -0.5
                else:
                    self.angular_vel = 0.5
                return
            
        

def main(args=None):
    # Initialize the rclpy
    rclpy.init(args=args)

    # Create the node
    halt_node = AvoidSym()

    try:
        # Spin the node so callbacks can be processed
        rclpy.spin(halt_node)
    except KeyboardInterrupt:
        pass
    finally:
        # close everything properly
        halt_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
