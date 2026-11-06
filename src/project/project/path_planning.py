import math
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose


class PathPlanningNode(Node):
    def __init__(self):
        super().__init__('path_planning')

        self.map_sub = self.create_subscription(
            OccupancyGrid, '/map', self.map_callback, 10
        )

        # Setup Nav2 Action Client
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

        # Lifecycle state client to verify bt_navigator is ACTIVE (state id == 3)
        self.bt_state_client = self.create_client(GetState, '/bt_navigator/get_state')
        self.nav2_is_active = False
        self.checking_state = False

        # Helpful visual aid for RViz
        self.goal_vis_pub = self.create_publisher(PoseStamped, '/selected_goal_vis', 10)

        self.global_map = None
        self.map_info = None
        self.is_navigating = False
        self.last_goal = None

        # Check every 1.0s instead of 0.5s to avoid spamming Nav2
        self.timer = self.create_timer(1.0, self.plan_and_navigate)

        self.get_logger().info("Path planning node has started")

    def check_nav2_active(self):
        """
        Asynchronously queries /bt_navigator/get_state to confirm it is ACTIVE (id=3).
        """
        if self.checking_state:
            return
        if not self.bt_state_client.service_is_ready():
            self.get_logger().info("Waiting for /bt_navigator/get_state service...")
            return

        self.checking_state = True
        req = GetState.Request()
        future = self.bt_state_client.call_async(req)
        future.add_done_callback(self._state_Callback)

    def _state_Callback(self, future):
        self.checking_state = False
        try:
            res = future.result()
            # State ID 3 == PRIMARY_STATE_ACTIVE
            if res.current_state.id == 3:
                self.nav2_is_active = True
                self.get_logger().info("bt_navigator is ACTIVE! Ready to send goals.")
            else:
                self.get_logger().info(
                    f"Waiting for bt_navigator to activate (current state: {res.current_state.label})..."
                )
        except Exception as e:
            self.get_logger().warn(f"Failed to check bt_navigator state: {e}")

    def map_callback(self, msg: OccupancyGrid):
        self.map_info = msg.info
        width = msg.info.width
        height = msg.info.height
        self.global_map = np.array(msg.data, dtype=np.int8).reshape((height, width))

    def find_largest_empty_space(self):
        if self.global_map is None or self.map_info is None:
            return None

        # Binary mask of known free space (0 = free)
        free_map = (self.global_map == 0).astype(np.uint8)

        # Erode free space by ~25cm (5 cells at 0.05m/cell) to keep goals away from walls
        kernel = np.ones((9, 9), np.uint8)
        safe_free_map = cv2.erode(free_map, kernel, iterations=1)

        # Fallback to un-eroded map if the known map is still tiny on startup
        if np.count_nonzero(safe_free_map) == 0:
            safe_free_map = free_map

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            safe_free_map, connectivity=8
        )

        if num_labels <= 1:
            self.get_logger().warn("No contiguous free space found in the map yet.")
            return None

        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        center_col, center_row = centroids[largest_label]
        r_idx, c_idx = int(round(center_row)), int(round(center_col))

        # If the geometric centroid lands outside the safe free blob (e.g. U-shaped room),
        # snap it to the closest valid pixel inside the largest blob
        if safe_free_map[r_idx, c_idx] == 0:
            ys, xs = np.where(labels == largest_label)
            dists = (ys - center_row) ** 2 + (xs - center_col) ** 2
            nearest_idx = np.argmin(dists)
            r_idx, c_idx = int(ys[nearest_idx]), int(xs[nearest_idx])

        res = self.map_info.resolution
        origin_x = self.map_info.origin.position.x
        origin_y = self.map_info.origin.position.y
        world_x = origin_x + (c_idx + 0.5) * res
        world_y = origin_y + (r_idx + 0.5) * res

        return world_x, world_y

    def plan_and_navigate(self):
        if self.is_navigating or self.global_map is None:
            return

        # 1. Ensure bt_navigator is in the ACTIVE lifecycle state first
        if not self.nav2_is_active:
            self.check_nav2_active()
            return

        target = self.find_largest_empty_space()
        if target is None:
            return

        target_x, target_y = target

        # Skip re-sending if the target hasn't shifted by more than 0.25 meters
        if self.last_goal is not None:
            dist = math.hypot(target_x - self.last_goal[0], target_y - self.last_goal[1])
            if dist < 0.25:
                return

        self.send_nav2_goal(target_x, target_y, yaw=0.0)

    def send_nav2_goal(self, x: float, y: float, yaw: float = 0.0):
        if not self.nav_client.wait_for_server(timeout_sec=1.0):
            self.get_logger().warn("Nav2 'navigate_to_pose' Action Server not available yet...")
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()

        goal_msg.pose.pose.position.x = float(x)
        goal_msg.pose.pose.position.y = float(y)
        goal_msg.pose.pose.position.z = 0.0

        goal_msg.pose.pose.orientation.x = 0.0
        goal_msg.pose.pose.orientation.y = 0.0
        goal_msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal_msg.pose.pose.orientation.w = math.cos(yaw / 2.0)

        self.goal_vis_pub.publish(goal_msg.pose)

        self.get_logger().info(f"Sending goal to Nav2: x={x:.2f}m, y={y:.2f}m")
        self.is_navigating = True
        self.last_goal = (x, y)

        send_goal_future = self.nav_client.send_goal_async(
            goal_msg,
            feedback_callback=self.feedback_callback
        )
        send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn("Nav2 rejected the goal!")
            self.is_navigating = False
            self.last_goal = None
            return

        self.get_logger().info("Nav2 accepted the goal! Robot is moving...")
        get_result_future = goal_handle.get_result_async()
        get_result_future.add_done_callback(self.get_result_callback)

    def feedback_callback(self, feedback_msg):
        dist_remaining = feedback_msg.feedback.distance_remaining
        self.get_logger().debug(f"Distance remaining to center: {dist_remaining:.2f}m")

    def get_result_callback(self, future):
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info("Reached the center of the empty space!")
        else:
            self.get_logger().warn(f"Navigation ended with status code: {status}")
            self.last_goal = None  # Allow retry if aborted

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