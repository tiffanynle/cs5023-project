import math
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose

class PathPlanningNode(Node):
    def __init__(self):
        super().__init__('seen_memory')

        self.map_sub = self.create_subscription(OccupancyGrid, '/map', self.map_callback, 10)

        # setup nav2 client to communicate to
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

        # helpful visual aid for rviz
        self.goal_vis_pub = self.create_publisher(PoseStamped, '/selected_goal_vis', 10)
        
        self.global_map = None
        self.map_info = None
        self.is_navigating = False

        self.timer = self.create_timer(0.5, self.plan_and_navigate)

        self.get_logger().info("Seen memory node has started")

    def map_callback(self, msg: OccupancyGrid):
        """
        Stores the SLAM map and on first call initialized seen map
        """
        self.map_info = msg.info
        width = msg.info.width
        height = msg.info.height
        
        # Convert 1D map array to 2D numpy array
        self.global_map = np.array(msg.data, dtype=np.int8).reshape((height, width))

        # Initialize the seen grid with -1 (unknown)
        # if self.seen_grid is None:
        #     self.seen_grid = np.full((height, width), -1, dtype=np.int8)
        #     self.get_logger().info(f"Initialized seen_grid: {width}x{height} at {msg.info.resolution} m/cell")

    def find_largest_empty_space(self):
        # Checks if global map exists
        if self.global_map is None or self.map_info is None:
            return None

        # Setup free space map 
        free_map = (self.global_map == 0).astype(np.uint8)

        # find all blobs
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            free_map, connectivity=8
        )

        # need at least 2 labels since label 0 will be background
        if num_labels <= 1:
            self.get_logger().warn("No contiguous free space found in the map yet.")
            return None

        # find largest blob and location
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        center_col, center_row = centroids[largest_label]
        r_idx, c_idx = int(round(center_row)), int(round(center_col))

        # convert from grid to map coordinates
        res = self.map_info.resolution
        origin_x = self.map_info.origin.position.x
        origin_y = self.map_info.origin.position.y
        world_x = origin_x + (c_idx + 0.5) * res
        world_y = origin_y + (r_idx + 0.5) * res

        return world_x, world_y

    def plan_and_navigate(self):
        """
        Timer callback: computes the target point and sends it to Nav2 if not currently busy.
        """
        if self.is_navigating or self.global_map is None:
            return

        target = self.find_largest_empty_space()
        if target is None:
            return

        target_x, target_y = target
        self.send_nav2_goal(target_x, target_y, yaw=0.0)

    def send_nav2_goal(self, x: float, y: float, yaw: float = 0.0):
        """
        Packages an (x, y, yaw) coordinate in the 'map' frame and sends it to Nav2.
        """
        if not self.nav_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().warn("Nav2 'navigate_to_pose' Action Server not available yet...")
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()

        # Position in meters
        goal_msg.pose.pose.position.x = float(x)
        goal_msg.pose.pose.position.y = float(y)
        goal_msg.pose.pose.position.z = 0.0

        # Orientation (convert desired yaw to quaternion)
        goal_msg.pose.pose.orientation.x = 0.0
        goal_msg.pose.pose.orientation.y = 0.0
        goal_msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal_msg.pose.pose.orientation.w = math.cos(yaw / 2.0)

        # Publish for RViz visualization
        self.goal_vis_pub.publish(goal_msg.pose)

        self.get_logger().info(f"Sending goal to Nav2: x={x:.2f}m, y={y:.2f}m")
        self.is_navigating = True

        # Send goal asynchronously and attach callbacks for acceptance and completion
        send_goal_future = self.nav_client.send_goal_async(
            goal_msg,
            feedback_callback=self.feedback_callback
        )
        send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        """
        Called when Nav2 accepts or rejects the target goal.
        """
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn("Nav2 rejected the goal!")
            self.is_navigating = False
            return

        self.get_logger().info("Nav2 accepted the goal! Robot is moving...")
        get_result_future = goal_handle.get_result_async()
        get_result_future.add_done_callback(self.get_result_callback)

    def feedback_callback(self, feedback_msg):
        """
        Optional: Called periodically while the robot is driving toward the goal.
        """
        dist_remaining = feedback_msg.feedback.distance_remaining
        self.get_logger().debug(f"Distance remaining to center: {dist_remaining:.2f}m")

    def get_result_callback(self, future):
        """
        Called when Nav2 finishes driving to the goal (or aborts/fails).
        """
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info("Reached the center of the empty space!")
        else:
            self.get_logger().warn(f"Navigation ended with status code: {status}")

        # Allow the node to plan a new goal on the next timer tick
        self.is_navigating = False

        
def main(args=None):
    rclpy.init(args=args)

    node = PathPlanningNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()