import math
import os
import time

import cv_bridge
import rclpy
import torch
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PointStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener
from ultralytics import YOLO
from visualization_msgs.msg import Marker, MarkerArray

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

        self.img_sub = Subscriber(
            self,
            Image,
            "/oakd/rgb/preview/image_raw",
            qos_profile=qos_profile_sensor_data,
        )
        self.scan_sub = Subscriber(
            self,
            LaserScan,
            "/scan",
            qos_profile=qos_profile_sensor_data,
        )

        # NOTE: ran into several timing and synchronization issues
        # when converting to get the landmark positions in the map frame
        # so we use the below to synchronize the image and scan messages
        self.sync = ApproximateTimeSynchronizer(
            [self.img_sub, self.scan_sub], queue_size=10, slop=0.1
        )
        self.sync.registerCallback(self.img_callback)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)

        # store the detected objects in memory
        # and their timestamp/position in the map frame
        self.memory = {}

        # landmark-related publishers
        self.landmark_pub = self.create_publisher(MarkerArray, "/landmarks", 10)
        self.marker_ids = {}

    # TODO: revise this so that it only captures and outputs landmarks?
    # alternatively we may also do this in here...
    # (store memory of already located objects)
    def img_callback(self, image_msg, scan_msg):
        # Only run model after enough time (inference timout)
        now = time.monotonic()
        if now - self.last_infer_time < self.infer_period:
            return
        self.last_infer_time = now

        # scan image
        image = self.bridge.imgmsg_to_cv2(image_msg, desired_encoding="bgr8")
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
            map_point = self.get_lidar_point(scan_msg)
            if map_point is not None:
                self.wait_for_map_transform(map_point, detected_target.get("name"))
                self.get_logger().info(
                    f"Mapped target {detected_target.get('name')} to map point: {map_point.point.x}, {map_point.point.y}, {map_point.point.z}"
                )

    def get_obj_position(self, scan):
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

        return self.get_lidar_point_in_map(scan, *closest)

    def get_lidar_point_in_map(self, scan, distance, angle):
        point = PointStamped()
        point.header = scan.header
        point.point.x = distance * math.cos(angle)
        point.point.y = distance * math.sin(angle)
        point.point.z = 0.0

        try:
            return self.tf_buffer.transform(point, "map", timeout=Duration(seconds=1.0))
        except Exception as e:
            self.get_logger().error(f"Failed to transform point to map frame: {e}")
            return None

    def get_lidar_point(self, scan):
        cone = math.radians(CONE_RANGE_DEG)
        candidates = []

        for i, distance in enumerate(scan.ranges):
            angle = scan.angle_min + i * scan.angle_increment
            angle = math.atan2(math.sin(angle), math.cos(angle))

            if not (-cone <= angle <= cone):
                continue
            if not math.isfinite(distance) or not (
                scan.range_min <= distance <= scan.range_max
            ):
                continue

            candidates.append((distance, angle))

        if not candidates:
            return None

        distance, angle = min(candidates, key=lambda item: item[0])

        point = PointStamped()
        point.header = scan.header
        point.point.x = distance * math.cos(angle)
        point.point.y = distance * math.sin(angle)
        point.point.z = 0.0
        return point

    def wait_for_map_transform(self, point, object_name):
        stamp = Time.from_msg(point.header.stamp)
        future = self.tf_buffer.wait_for_transform_async(
            "map", point.header.frame_id, stamp
        )
        future.add_done_callback(
            lambda completed: self.finish_map_transform(completed, point, object_name)
        )

    def finish_map_transform(self, future, point, object_name):
        try:
            future.result()
            map_point = self.tf_buffer.transform(point, "map")
        except TransformException as exc:
            self.get_logger().warning(f"Could not transform point: {exc}")
            return

        self.memory[object_name] = {
            "point": map_point,
            "timestamp": self.get_clock().now().to_msg(),
        }
        self.publish_landmarks()

    def publish_landmarks(self):
        marker_array = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        for object_name, entry in self.memory.items():
            marker_id = self.marker_ids.setdefault(object_name, len(self.marker_ids))
            point = entry["point"]

            sphere = Marker()
            sphere.header.frame_id = "map"
            sphere.header.stamp = stamp
            sphere.ns = "landmarks"
            sphere.id = marker_id * 2
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position.x = point.point.x
            sphere.pose.position.y = point.point.y
            sphere.pose.position.z = point.point.z
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = 0.18
            sphere.scale.y = 0.18
            sphere.scale.z = 0.18
            sphere.color.r = 0.1
            sphere.color.g = 0.9
            sphere.color.b = 0.2
            sphere.color.a = 1.0
            marker_array.markers.append(sphere)

            label = Marker()
            label.header.frame_id = "map"
            label.header.stamp = stamp
            label.ns = "landmark_labels"
            label.id = marker_id * 2 + 1
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = point.point.x
            label.pose.position.y = point.point.y
            label.pose.position.z = point.point.z + 0.3
            label.pose.orientation.w = 1.0
            label.scale.z = 0.2
            label.color.r = 1.0
            label.color.g = 1.0
            label.color.b = 1.0
            label.color.a = 1.0
            label.text = f"Landmark: {object_name}"
            marker_array.markers.append(label)

        self.landmark_pub.publish(marker_array)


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
