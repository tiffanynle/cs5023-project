import math
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus
from lifecycle_msgs.srv import GetState
from nav2_msgs.srv import ManageLifecycleNodes
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from tf2_ros import Buffer, TransformListener
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException
from geometry_msgs.msg import PoseStamped, TwistStamped
import os
from visualization_msgs.msg import Marker, MarkerArray


# Incremental search radii in meters (None = full map)
SEARCH_RADII_M = [1.5, 3.0, 4.5, 6.0, 7.5, 9.0, None]
MIN_CLUSTER_CELLS = 20  # Increased slightly to 20 for noise reduction
VISITED_CLEAR_RADIUS_M = 0.35  # Radius to mark as visited around reached goals


class PathPlanningNode(Node):
    def __init__(self):
        super().__init__('path_planning')

        # Setup to get the robot's current position for the radial search center
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Sub to SLAM map and Seen map
        self.map_sub = self.create_subscription(
            OccupancyGrid, '/map', self.map_callback, 10
        )
        self.seen_sub = self.create_subscription(
            OccupancyGrid, '/seen_map', self.seen_callback, 10
        )
        self.landmarks_sub = self.create_subscription(
            MarkerArray, '/landmarks', self.landmarks_callback, 10
        )
        self.landmarks = {}  # {object_name: (x, y)} in 'map' frame

        # Setup Nav2 Action Client
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

        # Lifecycle state client to verify bt_navigator is active
        self.bt_state_client = self.create_client(GetState, '/bt_navigator/get_state')
        # Lifecycle manager client to auto-recover if bond timeout aborts bringup
        self.lifecycle_mgr_client = self.create_client(
            ManageLifecycleNodes, '/lifecycle_manager_navigation/manage_nodes'
        )
        self.nav2_is_active = False
        self.checking_state = False
        self.last_state_check_time = 0.0  # Throttle state checks
        self.inactive_count = 0  # Track consecutive 'inactive' states

        # Helpful visual aids for RViz2
        self.goal_vis_pub = self.create_publisher(PoseStamped, '/selected_goal_vis', 10)
        self.combined_map_pub = self.create_publisher(OccupancyGrid, '/combined_map', 10)

        # publish for turning towards the path (prevents backing into the path forcing a stop)
        self.cmd_pub = self.create_publisher(TwistStamped, '/delib_path', 10)

        # map vars
        self.global_map = None  # copy of full SLAM map
        self.seen_map = None    # copy of seen map 
        self.map_info = None    # map metadata (dimensions)
        self.is_navigating = False  # keeps track whether the robot is navigating
        self.last_goal = None       # keeps track of the last goal traveled to
        self.active_radius_m = None  # tracks which radius ring was most recently selected
        self.visited_goals = []  # List of goal coords already reached or unreachable
        self.exploration_complete = False   # flag for exploration completion
        self.pending_target = None  # Stores coords while aligning yaw
        self.map_publish_counter = 0    # counts the number of times the map has been published to (for updating map)

        # Setup timer
        self.timer = self.create_timer(0.1, self.plan_and_navigate)

        self.get_logger().info("Path Planning Node has started")

    def verify_nav2_active(self):
        """
        Polls /bt_navigator/get_state every 3s.
        If stuck in 'inactive' due to lifecycle_manager aborting on a bond timeout,
        triggers STARTUP recovery automatically.
        """
        now = self.get_clock().now().nanoseconds / 1e9
        if self.checking_state or (now - self.last_state_check_time < 3.0):
            return

        if not self.bt_state_client.service_is_ready():
            self.get_logger().info(
                "Waiting for /bt_navigator/get_state service...",
                throttle_duration_sec=5.0
            )
            return

        self.checking_state = True
        self.last_state_check_time = now
        req = GetState.Request()
        future = self.bt_state_client.call_async(req)
        future.add_done_callback(self._state_callback)

    def _state_callback(self, future):
        """
        Checks state and requests STARTUP if stuck in inactive.
        """
        self.checking_state = False
        try:
            res = future.result()
            state_id = res.current_state.id
            state_label = res.current_state.label
            
            if state_id == 3:  # PRIMARY_STATE_ACTIVE
                self.nav2_is_active = True
                self.inactive_count = 0
                self.get_logger().info("bt_navigator is ACTIVE! Ready to send goals.")
            else:
                self.get_logger().info(
                    f"Waiting for bt_navigator to activate (current state: {state_label})..."
                )
                if state_id == 2:  # PRIMARY_STATE_INACTIVE
                    self.inactive_count += 1
                    if self.inactive_count >= 2 and self.lifecycle_mgr_client.service_is_ready():
                        self.get_logger().warn(
                            "bt_navigator stuck in inactive! Requesting lifecycle_manager STARTUP recovery..."
                        )
                        self.inactive_count = 0
                        mgr_req = ManageLifecycleNodes.Request()
                        mgr_req.command = 0  # STARTUP
                        self.lifecycle_mgr_client.call_async(mgr_req)
        except Exception as e:
            self.get_logger().warn(f"Failed to check bt_navigator state: {e}")

    def map_callback(self, msg: OccupancyGrid):
        """
        Updates slam map
        """
        self.map_info = msg.info
        width = msg.info.width
        height = msg.info.height
        self.global_map = np.array(msg.data, dtype=np.int8).reshape((height, width))

    def seen_callback(self, msg: OccupancyGrid):
        """
        Updates seen map
        """
        width = msg.info.width
        height = msg.info.height
        self.seen_map = np.array(msg.data, dtype=np.int8).reshape((height, width))

    def get_robot_pose(self):
        """
        Returns coord and orientation in the 'map' frame 
        """
        try:
            t = self.tf_buffer.lookup_transform(
                'map',
                'base_link',
                rclpy.time.Time()
            )
            x = t.transform.translation.x
            y = t.transform.translation.y
            q = t.transform.rotation
            yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            )
            return x, y, yaw
        except (LookupException, ConnectivityException, ExtrapolationException) as e:
            self.get_logger().debug(f"TF lookup failed: {e}")
            return None

    def build_masks(self, robot_x: float, robot_y: float):
        """
        Helper that computes the safe free map, the unseen mask, and the candidate map.
        """
        # Setup map pos vars
        height, width = self.global_map.shape
        res = self.map_info.resolution
        origin_x = self.map_info.origin.position.x
        origin_y = self.map_info.origin.position.y

        # Dilate ONLY real obstacles instead of eroding free space
        obstacles = (self.global_map >= 50).astype(np.uint8)
        kernel = np.ones((7, 7), np.uint8)
        inflated_obstacles = cv2.dilate(obstacles, kernel, iterations=1)
        safe_free_map = ((self.global_map == 0) & (inflated_obstacles == 0)).astype(np.uint8)
        if np.count_nonzero(safe_free_map) == 0:
            safe_free_map = (self.global_map == 0).astype(np.uint8)

        # Unseen map which combines seen_map with visited_goals
        unseen_mask = np.ones((height, width), dtype=np.uint8)
        if self.seen_map is not None and self.seen_map.shape == (height, width):
            unseen_mask = (self.seen_map == -1).astype(np.uint8)

        # Map visited goals
        clear_radius_cells = int(VISITED_CLEAR_RADIUS_M / res)
        for gx, gy in self.visited_goals:
            gc = int((gx - origin_x) / res)
            gr = int((gy - origin_y) / res)
            cv2.circle(unseen_mask, (gc, gr), clear_radius_cells, 0, -1)
        robot_c = int((robot_x - origin_x) / res)
        robot_r = int((robot_y - origin_y) / res)
        # Mark immediate radius of robot as seen so it moves forward
        cv2.circle(unseen_mask, (robot_c, robot_r), int(0.25 / res), 0, -1)

        candidate_map = safe_free_map & unseen_mask # combine SLAM and unseen maps
        return candidate_map, unseen_mask, robot_r, robot_c

    def publish_combined_map(self, robot_x: float, robot_y: float):
        """
        Publishes a composite OccupancyGrid (/combined_map)
        """
        # Get map data if exists
        if self.global_map is None or self.map_info is None:
            return
        height, width = self.global_map.shape
        res = self.map_info.resolution
        candidate_map, unseen_mask, robot_r, robot_c = self.build_masks(robot_x, robot_y)

        # Copy SLAM map
        combined = np.copy(self.global_map)

        # Color actual searchable candidate cells
        combined[candidate_map == 1] = 45

        # Draw the expansion radii rings
        ring_canvas = np.zeros((height, width), dtype=np.uint8)
        for r_m in SEARCH_RADII_M:
            if r_m is None:
                continue
            r_cells = int(r_m / res)

            # Highlight the active radius ring with 99, and other rings with 75
            if self.active_radius_m is not None and abs(r_m - self.active_radius_m) < 1e-3:
                ring_val = 99
                thickness = 2
            else:
                ring_val = 75
                thickness = 1

            cv2.circle(ring_canvas, (robot_c, robot_r), r_cells, ring_val, thickness)

        # Overlay the rings onto the combined map
        ring_mask = (ring_canvas > 0) & (combined < 100)
        combined[ring_mask] = ring_canvas[ring_mask].astype(np.int8)

        # Publish the combined OccupancyGrid
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.info = self.map_info
        msg.data = combined.flatten().tolist()
        self.combined_map_pub.publish(msg)

    def find_incremental_target(self, robot_x: float, robot_y: float):
        """
        Starts with a small radius around the robot and expands outward until an
        unseen contiguous free region is found.
        """
        # Get map data if exists
        if self.global_map is None or self.map_info is None:
            return None
        height, width = self.global_map.shape
        res = self.map_info.resolution
        origin_x = self.map_info.origin.position.x
        origin_y = self.map_info.origin.position.y

        # build the maps
        candidate_map, _, robot_r, robot_c = self.build_masks(robot_x, robot_y)

        # make sure there are enough unseen pixels to actually have a min clusters
        if np.count_nonzero(candidate_map) < MIN_CLUSTER_CELLS:
            self.active_radius_m = None
            return None

        # Expand radius outward from the robot
        for radius_m in SEARCH_RADII_M:
            if radius_m is not None:
                radial_mask = np.zeros((height, width), dtype=np.uint8)
                radius_cells = int(radius_m / res)
                cv2.circle(radial_mask, (robot_c, robot_r), radius_cells, 1, -1)
                local_candidates = candidate_map & radial_mask
            else:
                # Search the entire map
                local_candidates = candidate_map

            # Check if enough unseen pixels exist within this radius
            if np.count_nonzero(local_candidates) < MIN_CLUSTER_CELLS:
                continue

            # Extract the clusters and make sure there are enough
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                local_candidates, connectivity=8
            )
            if num_labels <= 1:
                continue

            # Makes sure a min cluster exists
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_area = np.max(areas)
            if max_area < MIN_CLUSTER_CELLS:
                continue

            # Record active radius for visualization
            self.active_radius_m = radius_m

            # Pick the largest unseen cluster within the current radius
            largest_label = 1 + int(np.argmax(areas))
            center_col, center_row = centroids[largest_label]
            r_idx, c_idx = int(round(center_row)), int(round(center_col))

            # Snap centroid to the nearest valid pixel inside the cluster if needed
            if local_candidates[r_idx, c_idx] == 0:
                ys, xs = np.where(labels == largest_label)
                dists = (ys - center_row) ** 2 + (xs - center_col) ** 2
                nearest_idx = np.argmin(dists)
                r_idx, c_idx = int(ys[nearest_idx]), int(xs[nearest_idx])

            # Find final target
            world_x = origin_x + (c_idx + 0.5) * res
            world_y = origin_y + (r_idx + 0.5) * res

            # Report target
            radius_str = f"{radius_m}m" if radius_m is not None else "FULL MAP"
            self.get_logger().info(
                f"Found unseen space (size: {max_area} cells) within radius {radius_str}"
            )
            return world_x, world_y

        self.active_radius_m = None
        return None

    @staticmethod
    def normalize_angle(angle: float) -> float:
        """Quickly normalizes angle"""
        return math.atan2(math.sin(angle), math.cos(angle))

    def publish_zero_vel(self):
        """Don't move yet"""
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = 0.0
        msg.twist.angular.z = 0.0
        self.cmd_pub.publish(msg)

    def plan_and_navigate(self):
        """Finds path and sends a navigation target to Nav2"""
        if self.global_map is None:
            return

        pose = self.get_robot_pose()
        if pose is None:
            return
        robot_x, robot_y, robot_yaw = pose

        # Publish the combined visualization map every 1.0s (every 10 ticks)
        self.map_publish_counter += 1
        if self.map_publish_counter >= 10:
            self.publish_combined_map(robot_x, robot_y)
            self.map_publish_counter = 0

        if self.is_navigating or self.exploration_complete:
            return

        # Verifies nav2 is active
        if not self.nav2_is_active:
            self.verify_nav2_active()
            return

        # Checks navigate_to_pose currently works and present
        if not self.nav_client.server_is_ready():
            self.get_logger().info(
                "Waiting for Nav2 'navigate_to_pose' action server to activate...",
                throttle_duration_sec=5.0
            )
            return

        # Pick a new target if we don't have a pending one
        if self.pending_target is None:
            target = self.find_incremental_target(robot_x, robot_y)
            self.publish_combined_map(robot_x, robot_y)

            if target is None:
                self.get_logger().info(
                    "All reachable space across the entire map has been explored!"
                )
                self.publish_zero_vel()
                self.save_map_with_landmarks()
                self.exploration_complete = True
            
                return

            self.pending_target = target
            self.get_logger().info(
                f"Selected target ({target[0]:.2f}, {target[1]:.2f}). Rotating to face target first..."
            )

        # Rotate in place until aligned with pending_target (avoids backing up hopefully)
        target_x, target_y = self.pending_target
        desired_yaw = math.atan2(target_y - robot_y, target_x - robot_x)
        yaw_error = self.normalize_angle(desired_yaw - robot_yaw)

        # If angle close enough skips turn
        if abs(yaw_error) > 0.15:
            cmd = TwistStamped()
            cmd.header.stamp = self.get_clock().now().to_msg()
            cmd.header.frame_id = 'base_link'
            cmd.twist.linear.x = 0.0
            turn_speed = max(0.25, min(0.6, abs(yaw_error) * 0.8))
            cmd.twist.angular.z = math.copysign(turn_speed, yaw_error)
            self.cmd_pub.publish(cmd)
            return

        # Stop spinning and send the goal to Nav2
        self.publish_zero_vel()
        self.pending_target = None
        self.send_nav2_goal(target_x, target_y, yaw=desired_yaw)

    def send_nav2_goal(self, x: float, y: float, yaw: float = 0.0):
        """Sets up message for nav2"""
        if not self.nav_client.wait_for_server(timeout_sec=1.0):
            self.get_logger().warn("Nav2 'navigate_to_pose' Action Server not available yet...")
            return

        # Setup goal message with proper instructions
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

        # Publish the goal
        self.goal_vis_pub.publish(goal_msg.pose)

        # Log and update vars
        self.get_logger().info(f"Sending goal to Nav2: x={x:.2f}m, y={y:.2f}m")
        self.is_navigating = True
        self.last_goal = (x, y)

        # Setup and send response callback
        send_goal_future = self.nav_client.send_goal_async(
            goal_msg,
            feedback_callback=self.feedback_callback
        )
        send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        """Checks for goal acceptance and if true sets up result callback"""
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn("Nav2 rejected the goal! Marking spot as visited to skip.")
            # Re-verify if bt_navigator became inactive instead of blindingly burning the goal
            self.nav2_is_active = False
            if self.last_goal is not None:
                self.visited_goals.append(self.last_goal)
            self.is_navigating = False
            return

        # Log and setup result callback
        self.get_logger().info("Nav2 accepted the goal! Robot is moving...")
        get_result_future = goal_handle.get_result_async()
        get_result_future.add_done_callback(self.get_result_callback)

    def feedback_callback(self, feedback_msg):
        """Simply returns the distance from goal"""
        dist_remaining = feedback_msg.feedback.distance_remaining
        self.get_logger().debug(f"Distance remaining: {dist_remaining:.2f}m")

    def get_result_callback(self, future):
        """Outputs the results once goal is reached or navigation errors out"""
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info("Reached target! Recording visited location.")
        else:
            self.get_logger().warn(
                f"Navigation ended with status {status}. Masking target to avoid getting stuck."
            )

        # Record the goal in visited_goals whether it succeeded or aborted so we don't repeat it
        if self.last_goal is not None:
            self.visited_goals.append(self.last_goal)

        self.is_navigating = False

    def landmarks_callback(self, msg: MarkerArray):
            """Stores detected landmarks from /landmarks (published by ultralytics.py)."""
            for marker in msg.markers:
                if marker.type == Marker.TEXT_VIEW_FACING and marker.ns == 'landmark_labels':
                    name = marker.text.replace('Landmark:', '').strip()
                    if not name:
                        name = f'landmark_{marker.id}'
                    self.landmarks[name] = (
                        marker.pose.position.x,
                        marker.pose.position.y,
                    )

    def save_map_with_landmarks(
            self,
            filename: str = 'explored_map_with_landmarks.png',
            scale: int = 4,
        ):
            """Renders /map with detected landmarks overlaid and saves it as a PNG."""
            if self.global_map is None or self.map_info is None:
                self.get_logger().warn("Cannot save map: no map data received yet.")
                return

            height, width = self.global_map.shape
            res = self.map_info.resolution
            origin_x = self.map_info.origin.position.x
            origin_y = self.map_info.origin.position.y

            # Convert OccupancyGrid (-1 unknown, 0 free, 100 occupied) to BGR image
            img = np.full((height, width, 3), 180, dtype=np.uint8)  # Gray = unknown
            img[self.global_map == 0] = (255, 255, 255)              # White = free
            img[self.global_map >= 50] = (0, 0, 0)                   # Black = occupied

            # Flip vertically so row 0 is at the top (matches RViz orientation)
            img = cv2.flip(img, 0)

            # Upscale with nearest-neighbor so grid cells stay sharp and text is legible
            img = cv2.resize(
                img, (width * scale, height * scale), interpolation=cv2.INTER_NEAREST
            )

            # Overlay each stored landmark
            for name, (wx, wy) in self.landmarks.items():
                col = (wx - origin_x) / res
                row = (height - 1) - (wy - origin_y) / res
                px = int(round(col * scale))
                py = int(round(row * scale))

                if 0 <= px < width * scale and 0 <= py < height * scale:
                    # Red dot with black border
                    cv2.circle(img, (px, py), 6, (0, 0, 255), -1)
                    cv2.circle(img, (px, py), 6, (0, 0, 0), 1)

                    # Label with white outline for readability over walls/free space
                    label_pos = (px + 8, max(15, py - 6))
                    cv2.putText(
                        img, name, label_pos,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA
                    )
                    cv2.putText(
                        img, name, label_pos,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1, cv2.LINE_AA
                    )
                else:
                    self.get_logger().warn(
                        f"Landmark '{name}' at ({wx:.2f}, {wy:.2f}) is outside map bounds."
                    )

            output_path = os.path.abspath(filename)
            cv2.imwrite(output_path, img)
            self.get_logger().info(
                f"Saved map with {len(self.landmarks)} landmark(s) to: {output_path}"
            )


def main(args=None):
    rclpy.init(args=args)
    node = PathPlanningNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()