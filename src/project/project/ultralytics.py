import math
import os
import time

import cv_bridge
import rclpy
import torch
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PointStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from tf2_ros import Buffer, TransformListener
from ultralytics import YOLO

# Prevent PyTorch MKL from using all CPU cores and causing crashes
torch.set_num_threads(2)

# viewing angle of the LiDAR scan to consider for object detection
CONE_RANGE_DEG = 30

# TODO: store objects seen in memory
TARGET_OBJECTS = {
    "person": 0,
    # "bottle": 39,
    # "cup": 41,
    # "fork": 42,
    # "knife": 43,
    # "spoon": 44,
    # "bowl": 45,
    # "banana": 46,
    # "apple": 47,
    # "laptop": 64,
}


class UltralyticsNode(Node):
    """Run YOLO detection on ROS2 image messages."""

    def __init__(self):
        super().__init__("ultralytics")
        self.bridge = cv_bridge.CvBridge()
        package_dir = get_package_share_directory("project")
        model_path = os.path.join(package_dir, "models", "yolo26n.pt")
        self.model = YOLO(model_path)

        self.last_infer_time = 0.0
        self.infer_period = 0.5  # Run inference at most 2 Hz

        self.img_publisher = self.create_publisher(
            Image, "/ultralytics/detection/image", 5
        )

        self.img_sub = self.create_subscription(
            Image,
            "/oakd/rgb/preview/image_raw",
            self.img_callback,
            qos_profile_sensor_data,
        )
        self.scan_sub = self.create_subscription(
            LaserScan, "/scan", self.scan_callback, 10
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # TODO: memory of some sort
        # store tgts that were detected and their timestamp or whatever
        self.memory = {}
        self.current_scan = None

    # TODO: revise this so that it only captures and outputs landmarks?
    # alternatively we may also do this in here...
    # (store memory of already located objects)
    def img_callback(self, message):
        # Only run model after enough time (inference timout)
        now = time.monotonic()
        if now - self.last_infer_time < self.infer_period:
            return
        self.last_infer_time = now

        # scan image
        image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        # https://docs.ultralytics.com/modes/predict#working-with-results
        results = self.model(image, verbose=False)
        result = results[0]
        self.get_logger().info(
            f"Detections: {result.verbose()}", throttle_duration_sec=5.0
        )

        # output results
        annotated = result.plot(show=False)
        self.img_publisher.publish(
            self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
        )

        # TODO: handling here
        # detect object in frame
        # -> somehow use lidar scan to map to detected object in frame
        # (projection?)
        # then we can get position of object wrt to the robot or something
        # update memory
        # update position somehow and add that to rviz map
        detected_targets = [
            o for o in result.summary() if o.get("name") in TARGET_OBJECTS
        ]

        # TODO: timestamps? of current_scan vs this image message may be off
        # NOTE: we only handle one object at a time for now
        if len(detected_targets) == 1:
            detected_target = detected_targets[0]
            self.get_logger().info(f"Detected target: {detected_target}")
            # TODO: get current position of the robot and map the detected object to the lidar scan
            map_point = self.get_obj_position()
            if map_point is not None:
                self.get_logger().info(
                    f"Mapped detected object to map point: {map_point.point}"
                )
                self.memory[detected_target.get("name")] = {
                    "position": map_point.point,
                    "timestamp": self.get_clock().now().to_msg(),
                }

    # TODO: store current scan?
    def scan_callback(self, msg):
        self.current_scan = msg

    def get_obj_position(self):
        scan = self.current_scan
        if scan is None:
            return None

        cone = math.radians(CONE_RANGE_DEG)
        left_points = []
        right_points = []

        for i, distance in enumerate(scan.ranges):
            angle = scan.angle_min + i * scan.angle_increment
            # normalizing?
            angle = math.atan2(math.sin(angle), math.cos(angle))

            if not (-cone <= angle <= cone):
                continue
            if not math.isfinite(distance) or not (
                scan.range_min <= distance <= scan.range_max
            ):
                continue

            point = (distance, angle)
            if angle < 0:
                left_points.append(point)
            else:
                right_points.append(point)

        # (distance, angle) pairs for the closest points on the left and right sides of the LiDAR scan
        left_closest = min(left_points, default=None, key=lambda p: p[0])
        right_closest = min(right_points, default=None, key=lambda p: p[0])

        closest = (
            left_closest
            if left_closest
            and (not right_closest or left_closest[0] < right_closest[0])
            else right_closest
        )

        return self.get_lidar_point_in_map(*closest)

    def get_lidar_point_in_map(self, distance, angle):
        point = PointStamped()
        point.header = self.current_scan.header
        point.point.x = distance * math.cos(angle)
        point.point.y = distance * math.sin(angle)
        point.point.z = 0.0

        return self.tf_buffer.transform(point, "map", timeout=Duration(seconds=0.1))


# TODO
# -> LiDAR/camera fusion?
# (may want to just do everything in one node)
# raycast -> get object detection -> somehow map this with the camera image maybe (???)
# (maybe can do an overlay)
# check if the overlay overlaps w the target object blah?

# simplifying assumptions (from talk)
# if multiple objects in a single frame -> just ignore it
# (alternatively we may just want to handle one at a time? lol)
# (but matching is hard)
# map closest raycast reading to the detected object


def main(args=None):
    rclpy.init(args=args)
    node = UltralyticsNode()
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
