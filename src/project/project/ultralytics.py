import os
import time
import torch
import cv_bridge
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from ultralytics import YOLO

# Prevent PyTorch MKL from using all CPU cores and causing crashes
torch.set_num_threads(2)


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

        self.publisher = self.create_publisher(Image, "/ultralytics/detection/image", 5)
        self.create_subscription(
            Image, "/oakd/rgb/preview/image_raw", self.callback, qos_profile_sensor_data
        )

    def callback(self, message):
        # Only run model after enough time (inference timout)
        now = time.monotonic()
        if now - self.last_infer_time < self.infer_period:
            return
        self.last_infer_time = now

        # scan image
        image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        results = self.model(image, verbose=False)
        result = results[0]
        self.get_logger().info(
            f"Detections: {result.verbose()}", throttle_duration_sec=5.0
        )

        # output results
        annotated = result.plot(show=False)
        self.publisher.publish(self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8"))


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