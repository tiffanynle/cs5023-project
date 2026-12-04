import math
import os
import time

import cv2 as cv
import cv_bridge
import numpy as np
import rclpy
import tf2_geometry_msgs
import torch
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PointStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener
from ultralytics import YOLO
from visualization_msgs.msg import Marker, MarkerArray

# Prevent PyTorch MKL from using all CPU cores and causing crashes
torch.set_num_threads(2)

# viewing angle of the LiDAR scan to consider for object detection
CONE_RANGE_DEG = 30
CAMERA_HFOV_DEG = 69.0
TARGET_RAY_HALF_WIDTH_DEG = 3.0
CAMERA_TO_LIDAR_YAW_OFFSET_RAD = 0.0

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
    "backpack": 24,
    "scissors": 76,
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
        self.camera_info_sub = Subscriber(
            self,
            CameraInfo,
            "/oakd/rgb/preview/camera_info",
            qos_profile=qos_profile_sensor_data,
        )

        # NOTE: ran into several timing and synchronization issues
        # when converting to get the landmark positions in the map frame
        # so we use the below to synchronize the image and scan messages
        self.sync = ApproximateTimeSynchronizer(
            [self.img_sub, self.scan_sub, self.camera_info_sub], queue_size=10, slop=0.1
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
    def img_callback(self, image_msg, scan_msg, camera_info_msg):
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
            f"Detections: {result.verbose()}", throttle_duration_sec=1.0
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
        self.get_logger().info(f"result summary: {result.summary()}")
        self.get_logger().info(f"Detected targets: {detected_targets}")

        # TODO: timestamps? of current_scan vs this image message may be off
        # NOTE: we only handle one object at a time for now
        if len(detected_targets) == 1:
            detected_target = detected_targets[0]

            if detected_target["name"] not in self.memory:
                self.get_logger().info(f"Detected target: {detected_target}")
                # TODO: get current position of the robot and map the detected object to the lidar scan
                map_point = self.get_lidar_point(
                    scan_msg,
                    detected_target,
                    image_msg.width,
                    image_msg.height,
                    camera_info_msg,
                )

                if map_point is not None:
                    self.get_logger().info(f"Map point: {map_point.header.frame_id}")
                    self.get_logger().info(
                        f"Map point: {map_point.point.x}, {map_point.point.y}, {map_point.point.z}"
                    )
                    self.finish_map_transform(map_point, detected_target["name"])

        self.publish_landmarks()

    def finish_map_transform(self, point, object_name):
        try:
            point.header.stamp = rclpy.time.Time(seconds=0).to_msg()
            map_point = self.tf_buffer.transform(
                point,
                "map",
                timeout=Duration(seconds=1.0),
            )
        except TransformException as exc:
            self.get_logger().warning(f"Could not transform landmark: {exc}")
            return

        self.get_logger().info(f"Map point: {map_point.header.frame_id}")
        self.get_logger().info(
            f"Map point: {map_point.point.x}, {map_point.point.y}, {map_point.point.z}"
        )

        self.memory[object_name] = {
            "point": map_point,
            "timestamp": self.get_clock().now().to_msg(),
        }

        self.get_logger().info(
            f"Stored {object_name} at x={map_point.point.x:.2f}, y={map_point.point.y:.2f}"
        )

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
            sphere.color.r = 1.0
            sphere.color.g = 0.0
            sphere.color.b = 0.0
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
            label.color.g = 0.0
            label.color.b = 0.0
            label.color.a = 1.0
            label.text = f"Landmark: {object_name}"
            marker_array.markers.append(label)

        self.landmark_pub.publish(marker_array)

    def get_lidar_point(self, scan, detected_target, image_width, image_height, info):
        if (info.width, info.height) != (image_width, image_height):
            self.get_logger().warning(
                "CameraInfo dimensions do not match preview image"
            )
            return None

        k = np.asarray(info.k, dtype=np.float64).reshape(3, 3)
        if k[0, 0] <= 0 or k[1, 1] <= 0:
            self.get_logger().warning("CameraInfo has invalid intrinsics")
            return None

        box = detected_target.get("box") or {}
        try:
            x1, y1, x2, y2 = (float(box[key]) for key in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            self.get_logger().warning(f"Invalid detection box: {box}")
            return None

        try:
            lidar_to_camera = self.tf_buffer.lookup_transform(
                info.header.frame_id,
                scan.header.frame_id,
                Time.from_msg(scan.header.stamp),
                timeout=Duration(seconds=1.0),
            )
        except TransformException as exc:
            self.get_logger().warning(f"Could not get LiDAR-to-camera transform: {exc}")
            return None

        camera_points = []
        for index, distance in enumerate(scan.ranges):
            if (
                not math.isfinite(distance)
                or not scan.range_min <= distance <= scan.range_max
            ):
                continue

            angle = scan.angle_min + index * scan.angle_increment
            point = PointStamped()
            point.header = scan.header
            point.point.x = distance * math.cos(angle)
            point.point.y = distance * math.sin(angle)
            point.point.z = 0.0

            transformed = tf2_geometry_msgs.do_transform_point(point, lidar_to_camera)
            xyz = transformed.point
            if xyz.z > 0:
                camera_points.append((xyz.x, xyz.y, xyz.z))

        if not camera_points:
            return None

        points = np.asarray(camera_points, dtype=np.float64)
        distortion = np.asarray(info.d, dtype=np.float64)
        if info.distortion_model == "equidistant":
            pixels, _ = cv.fisheye.projectPoints(
                points.reshape(-1, 1, 3),
                np.zeros((3, 1)),
                np.zeros((3, 1)),
                k,
                distortion.reshape(4, 1),
            )
        elif info.distortion_model in ("plumb_bob", "rational_polynomial"):
            if distortion.size == 0:
                distortion = np.zeros(5)
            pixels, _ = cv.projectPoints(
                points.reshape(-1, 1, 3),
                np.zeros((3, 1)),
                np.zeros((3, 1)),
                k,
                distortion,
            )
        else:
            self.get_logger().warning(
                f"Unsupported camera distortion model: {info.distortion_model}"
            )
            return None

        pixels = pixels.reshape(-1, 2)
        inside = (
            (pixels[:, 0] >= x1)
            & (pixels[:, 0] <= x2)
            & (pixels[:, 1] >= y1)
            & (pixels[:, 1] <= y2)
        )
        matches = points[inside]
        if len(matches) == 0:
            self.get_logger().warning("No LiDAR returns project inside detection box")
            return None

        # Split large depth gaps, then use the densest cluster; tune the gap for the sensor.
        ordered = matches[np.argsort(matches[:, 2])]
        clusters = np.split(ordered, np.flatnonzero(np.diff(ordered[:, 2]) > 0.25) + 1)
        cluster = max(
            clusters, key=lambda group: (len(group), -float(np.median(group[:, 2])))
        )
        xyz = np.median(cluster, axis=0)

        result = PointStamped()
        result.header.frame_id = info.header.frame_id
        result.header.stamp = scan.header.stamp
        result.point.x, result.point.y, result.point.z = map(float, xyz)
        return result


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
