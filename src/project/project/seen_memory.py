import math
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from tf2_ros import Buffer, TransformListener
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException

# Camera viewing cone parameters
CONE_RANGE_M = 1.0          # landmark detection distance (how far a landmark can be for it to be considered seen) (meters)
CAMERA_HFOV_DEG = 50.0      # TurtleBot 4 FOV (degrees)
RAY_ANGLE_STEP_DEG = 1.0    # Angular resolution of raycasting (degrees)
TURTLE_RADIUS_M = 0.18      # Robot physical radius (meters)


class SeenMemoryNode(Node):
    def __init__(self):
        super().__init__('seen_memory')

        # Setup to get the robot's current position
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Sub to SLAM map 
        self.map_sub = self.create_subscription(
            OccupancyGrid, '/map', self.map_callback, 10
        )

        # Publish seen map
        self.seen_map_pub = self.create_publisher(OccupancyGrid, '/seen_map', 10)

        # map vars
        self.global_map = None  # copy of full SLAM map
        self.seen_grid = None   # setup for seen space
        self.map_info = None    # map metadata (dimensions)

        # Setup timer
        self.timer = self.create_timer(0.2, self.update_seen_space)

        self.get_logger().info("Seen memory node has started")

    def map_callback(self, msg: OccupancyGrid):
        """
        Stores the SLAM map, initializes seen_grid on first call, and preserves
        seen history whenever slam_toolbox dynamically edits the map
        """
        # SEtup map vars
        new_width = msg.info.width
        new_height = msg.info.height
        new_res = msg.info.resolution
        new_origin_x = msg.info.origin.position.x
        new_origin_y = msg.info.origin.position.y

        # Unpack map into a 2d array
        self.global_map = np.array(msg.data, dtype=np.int8).reshape((new_height, new_width))

        # Initialize the seen grid if first run through
        if self.seen_grid is None:
            self.seen_grid = np.full((new_height, new_width), -1, dtype=np.int8)
            self.map_info = msg.info
            self.get_logger().info(
                f"Initialized seen_grid: {new_width}x{new_height} at {new_res:.3f} m/cell"
            )
            return

        # Check if slam_toolbox resized the map or shifted its origin
        old_width = self.map_info.width
        old_height = self.map_info.height
        old_origin_x = self.map_info.origin.position.x
        old_origin_y = self.map_info.origin.position.y

        # Check if any important map info has changed
        if (
            new_width != old_width
            or new_height != old_height
            or abs(new_origin_x - old_origin_x) > 1e-4
            or abs(new_origin_y - old_origin_y) > 1e-4
        ):
            new_seen_grid = np.full((new_height, new_width), -1, dtype=np.int8)

            # Calculate cell offset of the old grid inside the new grid
            col_offset = int(round((old_origin_x - new_origin_x) / new_res))
            row_offset = int(round((old_origin_y - new_origin_y) / new_res))

            # Overlapping bounds in the new grid
            r_start_new = max(0, row_offset)
            r_end_new = min(new_height, row_offset + old_height)
            c_start_new = max(0, col_offset)
            c_end_new = min(new_width, col_offset + old_width)

            # Corresponding bounds in the old grid
            r_start_old = max(0, -row_offset)
            r_end_old = r_start_old + (r_end_new - r_start_new)
            c_start_old = max(0, -col_offset)
            c_end_old = c_start_old + (c_end_new - c_start_new)

            if r_end_new > r_start_new and c_end_new > c_start_new:
                new_seen_grid[r_start_new:r_end_new, c_start_new:c_end_new] = (
                    self.seen_grid[r_start_old:r_end_old, c_start_old:c_end_old]
                )

            self.seen_grid = new_seen_grid

        self.map_info = msg.info

    def update_seen_space(self):
        """
        Looks up the robot's current pose and raycasts a viewing cone at a identfiable range (1m rn) 
        in front of the robot, marking seen free cells as 0 in seen_grid.
        """
        if self.global_map is None or self.seen_grid is None or self.map_info is None:
            return

        # Find current robot position 
        try:
            t = self.tf_buffer.lookup_transform(
                'map',
                'base_link',
                rclpy.time.Time()
            )
        except (LookupException, ConnectivityException, ExtrapolationException) as e:
            self.get_logger().debug(f"Could not transform base_link to map: {e}")
            return
        robot_x = t.transform.translation.x
        robot_y = t.transform.translation.y

        # Extract accurate yaw angle
        q = t.transform.rotation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )

        # Find position details
        res = self.map_info.resolution
        origin_x = self.map_info.origin.position.x
        origin_y = self.map_info.origin.position.y
        height, width = self.seen_grid.shape

        # Mark the robot's immediate physical radius as seen
        robot_c = int(math.floor((robot_x - origin_x) / res))
        robot_r = int(math.floor((robot_y - origin_y) / res))
        fp_cells = int(math.ceil(TURTLE_RADIUS_M / res))
        for dr in range(-fp_cells, fp_cells + 1):
            for dc in range(-fp_cells, fp_cells + 1):
                if dr * dr + dc * dc <= fp_cells * fp_cells:
                    rr = robot_r + dr
                    cc = robot_c + dc
                    if 0 <= rr < height and 0 <= cc < width:
                        if self.global_map[rr, cc] == 0:
                            self.seen_grid[rr, cc] = 0

        # Raycast the identifying distance cone across the camera's horizontal FOV
        half_fov_rad = math.radians(CAMERA_HFOV_DEG / 2.0)
        angle_step_rad = math.radians(RAY_ANGLE_STEP_DEG)
        num_rays = int(round(CAMERA_HFOV_DEG / RAY_ANGLE_STEP_DEG)) + 1

        # Step by half a grid cell (0.025m) so no diagonal grid cells are skipped
        dist_step = res * 0.5
        num_steps = int(round(CONE_RANGE_M / dist_step)) + 1

        # Go through each ray
        for i in range(num_rays):
            ray_angle = (yaw - half_fov_rad) + i * angle_step_rad
            cos_a = math.cos(ray_angle)
            sin_a = math.sin(ray_angle)

            for step in range(1, num_steps):
                d = step * dist_step
                wx = robot_x + d * cos_a
                wy = robot_y + d * sin_a

                c = int(math.floor((wx - origin_x) / res))
                r = int(math.floor((wy - origin_y) / res))

                # Stop ray if it leaves the map bounds
                if not (0 <= r < height and 0 <= c < width):
                    break

                cell_val = self.global_map[r, c]

                # Stop ray if it hits an obstacle/wall in the SLAM map
                if cell_val >= 50:
                    self.seen_grid[r, c] = 100
                    break

                # Mark cell as visually seen
                self.seen_grid[r, c] = 0

        self.publish_seen_map()

    def publish_seen_map(self):
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.info = self.map_info
        msg.data = self.seen_grid.flatten().tolist()
        self.seen_map_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)

    node = SeenMemoryNode()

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