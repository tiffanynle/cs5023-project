import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped

class Controller(Node):
    def __init__(self):
        # init node
        super().__init__("robot_controller")

        # filter final message to publish to /cmd_vel
        self.publisher = self.create_publisher(TwistStamped, "/cmd_vel", 10)

        # first subscribe to all topics corresponding to the individual behaviors
        # we use one callback to filter and prioritize actions by topic
        self.halt_sub = self.create_subscription(TwistStamped, "/halt_collision", lambda msg: self.callback(msg, "/halt_collision"), 10)
        self.teleop_sub = self.create_subscription(TwistStamped, "/teleop", lambda msg: self.callback(msg, "/teleop"), 10)
        self.sym_sub = self.create_subscription(TwistStamped, "/obj_sensor", lambda msg: self.callback(msg, "/obj_sensor"), 10)
        self.turn_sub = self.create_subscription(TwistStamped, "/random_turn", lambda msg: self.callback(msg, "/random_turn"), 10)
        self.forward_sub = self.create_subscription(TwistStamped, "/forward", lambda msg: self.callback(msg, "/forward"), 10)

        self.halt_vel = None
        self.teleop_vel = None
        self.obj_vel = None
        self.turn_vel = None
        self.forward_vel = None
        
        self.teleop_timer = 0

        # timer setup
        timer_period = 0.2  # seconds
        self.timer = self.create_timer(timer_period, self.timer_callback)

    def timer_callback(self):
        if self.halt_vel:
            self.get_logger().info("Collision detected. Halting...")
            self.publisher.publish(self.halt_vel)
        elif self.teleop_vel:
            self.get_logger().info("Keyboard teleop command received...")
            self.publisher.publish(self.teleop_vel)
            self.teleop_timer -= 1
            
            # Reset teleop after timer
            if self.teleop_timer == 0:
                self.teleop_vel = None
        elif self.obj_vel:
            self.get_logger().info("Obstacle detected. Turning...")
            self.publisher.publish(self.obj_vel)
        elif self.turn_vel:
            self.get_logger().info("Moved forward 1ft. Turning...")
            self.publisher.publish(self.turn_vel)
        elif self.forward_vel:
            self.get_logger().info("Driving forward...")
            self.publisher.publish(self.forward_vel)

        self.halt_vel = None
        self.obj_vel = None
        self.turn_vel = None
        self.forward_vel = None


    def callback(self, msg, topic):
        if topic == "/halt_collision":
            self.halt_vel = msg
            return
        elif topic == "/teleop":
            self.teleop_vel = msg
            self.teleop_timer = 5
            return
        elif topic == "/obj_sensor":
            self.obj_vel = msg
            return
        elif topic == "/random_turn":
            self.turn_vel = msg
            return
        elif topic == "/forward":
            self.forward_vel = msg
            return
        
def main(args=None):
    rclpy.init(args=args)

    node = Controller()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
