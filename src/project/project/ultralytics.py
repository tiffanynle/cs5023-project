import os

import cv_bridge
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from ultralytics import YOLO


class UltralyticsNode(Node):
    """Run YOLO detection on ROS2 image messages."""

    def __init__(self):
        """Initialize the ROS2 node, model, and image interfaces."""
        super().__init__("ultralytics")
        self.bridge = cv_bridge.CvBridge()
        # find package dir where the model is stored
        package_dir = get_package_share_directory("project")
        model_path = os.path.join(package_dir, "models", "yolo26n.pt")
        self.model = YOLO(model_path)

        self.publisher = self.create_publisher(Image, "/ultralytics/detection/image", 5)
        self.create_subscription(
            Image, "/oakd/rgb/preview/image_raw", self.callback, qos_profile_sensor_data
        )

    def callback(self, message):
        """Publish the annotated camera frame."""
        image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        
        # Disable YOLO's default verbose terminal output
        results = self.model(image, verbose=False)
        result = results[0]
        
        # Use ROS2s throttled logger to print every 5 seconds
        self.get_logger().info(f"Detections: {result.verbose()}", throttle_duration_sec=5.0)
        
        annotated = result.plot(show=False)
        self.publisher.publish(self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8"))


def main(args=None):
    """Start the ROS2 node."""
    rclpy.init(args=args)
    node = UltralyticsNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()