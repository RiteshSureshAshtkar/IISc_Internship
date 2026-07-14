#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import math
from tf2_ros import TransformListener, Buffer
from geometry_msgs.msg import TransformStamped, Point
from visualization_msgs.msg import Marker
from std_msgs.msg import ColorRGBA

class RelativePoseNode(Node):
    def __init__(self):
        super().__init__('relative_pose_node')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.timer = self.create_timer(1.0, self.timer_callback)

        # Create a publisher for Marker messages
        self.marker_pub = self.create_publisher(Marker, '/visualization_marker', 10)

    def timer_callback(self):
        try:
            # Get transform from TB3_1/base_footprint to TB3_2/base_footprint
            trans: TransformStamped = self.tf_buffer.lookup_transform(
                'TB3_1/base_footprint',  # target frame
                'TB3_2/base_footprint',  # source frame
                rclpy.time.Time()
            )

            # --- Calculation (from original script) ---
            dx = trans.transform.translation.x
            dy = trans.transform.translation.y
            distance = math.sqrt(dx**2 + dy**2)
            bearing = math.atan2(dy, dx)  # in radians

            self.get_logger().info(f"Distance: {distance:.2f} m, Bearing: {math.degrees(bearing):.2f}°")

            # --- Visualization with Markers (Corrected code) ---
            marker = Marker()
            marker.header.frame_id = 'TB3_1/base_footprint'
            marker.header.stamp = self.get_clock().now().to_msg()
            
            marker.ns = "relative_transform"
            marker.id = 0
            marker.type = Marker.ARROW  # Use an arrow type
            marker.action = Marker.ADD
            
            # The pose of the marker itself is now an identity pose
            # because its shape is defined by the points list.
            marker.pose.position.x = 0.0
            marker.pose.position.y = 0.0
            marker.pose.position.z = 0.0
            marker.pose.orientation.x = 0.0
            marker.pose.orientation.y = 0.0
            marker.pose.orientation.z = 0.0
            marker.pose.orientation.w = 1.0

            # The scale now only defines the width/thickness of the arrow
            marker.scale.x = 0.05
            marker.scale.y = 0.05
            marker.scale.z = 0.05
            
            # Set the color of the arrow (red with full opacity)
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 1.0

            # Define the start and end points of the arrow
            # The start point is the origin of the marker's frame_id (TB3_1/base_footprint)
            start_point = Point()
            start_point.x = 0.0
            start_point.y = 0.0
            start_point.z = 0.0
            
            # The end point is the translation vector from the transform lookup
            end_point = Point()
            end_point.x = trans.transform.translation.x
            end_point.y = trans.transform.translation.y
            end_point.z = trans.transform.translation.z

            marker.points.append(start_point)
            marker.points.append(end_point)

            marker.lifetime.sec = 1  # Make the marker last for 1 second

            # Publish the marker
            self.marker_pub.publish(marker)

        except Exception as e:
            self.get_logger().warn(f'Could not transform: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = RelativePoseNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()