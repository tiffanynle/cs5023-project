import math
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid

class SeenMemoryNode(Node):
    def __init__(self):
        super().__init__('seen_memory')

        self.map_sub = self.create_subscription(OccupancyGrid, '/map', self.map_callback, 10)
        self.seen_map_pub = self.create_publisher(OccupancyGrid, '/seen_map', 10)

        self.global_map = None
        self.seen_grid = None
        self.map_info = None

        # self.timer = self.create_timer(0.5, self.update_seen_space)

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
        if self.seen_grid is None:
            self.seen_grid = np.full((height, width), -1, dtype=np.int8)
            self.get_logger().info(f"Initialized seen_grid: {width}x{height} at {msg.info.resolution} m/cell")


def main(args=None):
    rclpy.init(args=args)

    node = SeenMemoryNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()