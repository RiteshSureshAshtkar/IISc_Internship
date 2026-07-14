#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster

class WorldTF(Node):
    def __init__(self):
        super().__init__('world_tf_publisher')

        self.br = StaticTransformBroadcaster(self)
        transforms = []

        for i in range(15): 
            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id = "world"
            t.child_frame_id = f"TB3_{i+1}/odom"
            
            # IDENTITY TRANSFORM (No Shift)
            t.transform.translation.x = 0.0 
            t.transform.translation.y = 0.0
            t.transform.translation.z = 0.0
            t.transform.rotation.w = 1.0  
            transforms.append(t)

        self.br.sendTransform(transforms)
        self.get_logger().info("Static world->odom (Identity) transforms published")

def main(args=None):
    rclpy.init(args=args)
    node = WorldTF()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == "__main__":
    main()
