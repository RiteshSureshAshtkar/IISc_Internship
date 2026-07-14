#!/usr/bin/env python3
"""Two-TurtleBot diagonal position swap using a Collision Cone CBF (C3BF)."""

import math
import socket
import struct
import zlib

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from phasespace_msgs.msg import Markers
from visualization_msgs.msg import Marker, MarkerArray


class C3BFController(Node):
    """C3BF safety filter and differential-drive tracker for TB3_1/TB3_2."""

    def __init__(self):
        super().__init__('c3bf_controller')

        # C3BF and tracking parameters from the supplied controller.
        self.r_a, self.gamma_cbf, self.dt = 1.5, 3.0, 0.02
        self.sense, self.b_inflate, self.u_max = 2.5 * self.r_a, 1.5, 2.0
        self.v_max, self.omega_max, self.kp, self.kv = 0.22, 1.5, 0.5, 1.0
        self.gamma_ig = [1.0, 1.0]
        self.gamma_i = [1.0, 1.0]
        self.gamma_ih = [0.0, 1.0]
        self.delta_bar, self.alpha_bar, self.gamma_kf = 0.0, 2.0, 0.0

        # Original arena side positions and exchanged final destinations.
        # They are intentionally not diagonal: each robot starts on a side.
        self.p = np.array([[0.60, 2.13], [3.80, 1.43]], dtype=float)
        self.v = np.zeros((2, 2), dtype=float)
        self.yaw = np.zeros(2)
        self.goal = np.array([[3.80, 2.13], [0.60, 1.43]], dtype=float)
        # Passing lanes avoid the degenerate symmetric head-on trajectory.
        self.waypoint = np.array([[1.70, 2.75], [2.70, 0.81]], dtype=float)
        self.waypoint_reached = [False, False]
        self.goal_tolerance = 0.05
        self.u_last_norm = np.zeros(2)
        self.min_dist = float('inf')
        self.received_state = [False, False]
        self.paths = [[], []]

        # State source: use ``odom`` for Gazebo or ``mocap`` for the physical
        # projector arena.  The marker IDs retain the hardware pairs used in
        # mission.cpp and can be overridden at launch.
        self.declare_parameter('state_source', 'odom')
        self.declare_parameter('agent_1_namespace', 'TB3_1')
        self.declare_parameter('agent_2_namespace', 'TB3_2')
        self.declare_parameter('agent_1_marker_a', 21)
        self.declare_parameter('agent_1_marker_b', 20)
        self.declare_parameter('agent_2_marker_a', 9)
        self.declare_parameter('agent_2_marker_b', 8)
        self.declare_parameter('udp_ip', '127.0.0.1')
        self.declare_parameter('udp_port', 5005)
        self.state_source = self.get_parameter('state_source').value
        self.namespaces = [self.get_parameter('agent_1_namespace').value,
                           self.get_parameter('agent_2_namespace').value]
        self.marker_pairs = [(self.get_parameter('agent_1_marker_a').value,
                              self.get_parameter('agent_1_marker_b').value),
                             (self.get_parameter('agent_2_marker_a').value,
                              self.get_parameter('agent_2_marker_b').value)]
        self.previous_mocap_position = [None, None]
        self.previous_mocap_time = [None, None]
        self.udp_destination = (self.get_parameter('udp_ip').value,
                                self.get_parameter('udp_port').value)
        self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self.cmd_pub = [
            self.create_publisher(Twist, f'/{self.namespaces[0]}/cmd_vel', 10),
            self.create_publisher(Twist, f'/{self.namespaces[1]}/cmd_vel', 10),
        ]
        self.path_pub = [
            self.create_publisher(Path, '/TB3_1/path', 10),
            self.create_publisher(Path, '/TB3_2/path', 10),
        ]
        self.marker_pub = self.create_publisher(MarkerArray, '/c3bf_markers', 10)
        if self.state_source == 'mocap':
            self.create_subscription(Markers, '/phasespace/markers', self.mocap_callback,
                                     qos_profile_sensor_data)
        elif self.state_source == 'odom':
            self.create_subscription(Odometry, f'/{self.namespaces[0]}/odom',
                                     lambda msg: self.odom_callback(0, msg), 10)
            self.create_subscription(Odometry, f'/{self.namespaces[1]}/odom',
                                     lambda msg: self.odom_callback(1, msg), 10)
        else:
            raise ValueError("state_source must be 'odom' or 'mocap'")
        self.create_timer(self.dt, self.control_loop)
        self.create_timer(0.1, self.publish_viz)
        self.get_logger().info(
            f'C3BF side-swap controller started with {self.state_source} state input; '
            'waiting for both robot states.')

    def odom_callback(self, index, msg):
        self.p[index] = [msg.pose.pose.position.x, msg.pose.pose.position.y]
        q = msg.pose.pose.orientation
        self.yaw[index] = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                                     1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        linear_speed = msg.twist.twist.linear.x
        self.v[index] = linear_speed * np.array([math.cos(self.yaw[index]), math.sin(self.yaw[index])])
        self.received_state[index] = True

    def mocap_callback(self, msg):
        """Use two PhaseSpace markers per robot: midpoint is position, pair direction is heading."""
        marker_by_id = {marker.id: marker for marker in msg.markers}
        now = self.get_clock().now().nanoseconds * 1e-9
        for index, (marker_a, marker_b) in enumerate(self.marker_pairs):
            if marker_a not in marker_by_id or marker_b not in marker_by_id:
                continue
            first, second = marker_by_id[marker_a], marker_by_id[marker_b]
            position = np.array([(first.x + second.x) / 2.0, (first.y + second.y) / 2.0])
            self.yaw[index] = math.atan2(second.y - first.y, second.x - first.x)
            previous_position = self.previous_mocap_position[index]
            previous_time = self.previous_mocap_time[index]
            if previous_position is not None and previous_time is not None:
                elapsed = now - previous_time
                if 1e-4 < elapsed <= 1.0:
                    self.v[index] = (position - previous_position) / elapsed
            self.p[index] = position
            self.previous_mocap_position[index] = position
            self.previous_mocap_time[index] = now
            self.received_state[index] = True

    def broadcast_udp(self):
        """Packet format consumed by receiver.py/projector: state, count, ID/x/y, CRC."""
        payload = struct.pack('<II', 1, 2)  # STATE_SPLAY, two agents
        for index in range(2):
            payload += struct.pack('<Iff', index + 1, float(self.p[index, 0]), float(self.p[index, 1]))
        packet = payload + struct.pack('<I', zlib.crc32(payload) & 0xFFFFFFFF)
        self.udp_socket.sendto(packet, self.udp_destination)

    def eff_gain(self, index):
        speed = np.linalg.norm(self.v[index])
        heading = self.yaw[index]
        rotation = np.array([[math.cos(heading), -math.sin(heading)],
                             [math.sin(heading), math.cos(heading)]])
        return rotation @ np.diag([1.0, max(0.1, speed)]) @ rotation.T

    def c3bf_accel(self, index):
        other = 1 - index
        target = self.goal[index] if self.waypoint_reached[index] else self.waypoint[index]
        u_nom = self.kp * (target - self.p[index]) - self.kv * self.v[index]

        p_ik = self.p[other] - self.p[index]
        v_ik = self.v[other] - self.v[index]
        distance, relative_speed = np.linalg.norm(p_ik), np.linalg.norm(v_ik)
        if distance > self.sense:
            return u_nom
        if distance <= self.r_a:
            return -self.v[index] / self.dt  # emergency brake
        if relative_speed < 1e-6:
            return u_nom

        root = math.sqrt(max(1e-6, distance ** 2 - self.r_a ** 2))
        barrier = p_ik @ v_ik + relative_speed * root
        p_barrier = p_ik + (root / relative_speed) * v_ik
        p_barrier_norm = np.linalg.norm(p_barrier)
        lie_f = relative_speed ** 2 + relative_speed * (p_ik @ v_ik) / root

        position_error = self.b_inflate * np.linalg.norm(self.p[index])
        velocity_error = self.b_inflate * np.linalg.norm(self.v[index])
        other_input = self.u_last_norm[other]
        g_ih, g_ig, g_i = self.gamma_ih[index], self.gamma_ig[index], self.gamma_i[index]
        disturbance = (
            self.gamma_kf * math.sqrt(distance ** 2 + relative_speed ** 2) * p_barrier_norm
            + self.delta_bar * p_barrier_norm + self.alpha_bar * other_input * p_barrier_norm
            + g_ih * other_input * math.sqrt(distance ** 2 + relative_speed ** 2) * p_barrier_norm
            + (g_ih + 1.0) * (position_error + velocity_error) * other_input * p_barrier_norm
        )
        denominator = max(1e-6, g_i / (g_ig * (position_error + velocity_error + 1e-6)) * p_barrier_norm ** 2)
        s_max = (lie_f - disturbance + self.gamma_cbf * barrier) / denominator
        s_reference = (p_barrier @ u_nom) / (p_barrier_norm ** 2 + 1e-6)
        return self.eff_gain(index) @ p_barrier * min(s_reference, min(0.0, s_max))

    def publish_stop(self, index):
        self.cmd_pub[index].publish(Twist())

    def control_loop(self):
        if not all(self.received_state):
            return
        self.broadcast_udp()
        for index in range(2):
            if not self.waypoint_reached[index] and np.linalg.norm(self.waypoint[index] - self.p[index]) < self.goal_tolerance:
                self.waypoint_reached[index] = True
                self.get_logger().info(f'TB3_{index + 1} reached its passing waypoint.')
            if np.linalg.norm(self.goal[index] - self.p[index]) < self.goal_tolerance:
                self.v[index] = np.zeros(2)
                self.publish_stop(index)
                continue

            acceleration = np.clip(self.c3bf_accel(index), -self.u_max, self.u_max)
            self.u_last_norm[index] = np.linalg.norm(acceleration)
            self.v[index] += self.dt * acceleration
            speed = np.linalg.norm(self.v[index])
            if speed > self.v_max:
                self.v[index] *= self.v_max / speed
                speed = self.v_max

            command = Twist()
            if speed > 0.01:
                desired_yaw = math.atan2(self.v[index, 1], self.v[index, 0])
                error = (desired_yaw - self.yaw[index] + math.pi) % (2.0 * math.pi) - math.pi
                if error > math.pi / 2:
                    error -= math.pi
                elif error < -math.pi / 2:
                    error += math.pi
                command.linear.x = float(np.clip(speed * math.cos(error), -self.v_max, self.v_max))
                command.angular.z = float(np.clip(3.0 * error, -self.omega_max, self.omega_max))
            self.cmd_pub[index].publish(command)

        for index in range(2):
            self.paths[index].append(tuple(self.p[index]))
        distance = np.linalg.norm(self.p[0] - self.p[1])
        self.min_dist = min(self.min_dist, distance)
        self.get_logger().info(f'distance={distance:.2f} m; minimum={self.min_dist:.2f} m', throttle_duration_sec=1.0)

    def publish_viz(self):
        if not all(self.received_state):
            return
        now = self.get_clock().now().to_msg()
        markers = MarkerArray()
        colors = [(0.1, 0.37, 0.66), (0.78, 0.11, 0.15)]
        for index in range(2):
            path = Path()
            path.header.frame_id, path.header.stamp = 'odom', now
            for x, y in self.paths[index]:
                pose = PoseStamped()
                pose.header.frame_id, pose.pose.position.x, pose.pose.position.y = 'odom', x, y
                path.poses.append(pose)
            self.path_pub[index].publish(path)
            for marker_id, point, namespace, scale, color in [
                (index, self.goal[index], 'goals', 0.20, colors[index]),
                (index + 10, self.waypoint[index], 'passing_waypoints', 0.12, (1.0, 0.8, 0.0)),
            ]:
                marker = Marker()
                marker.header.frame_id, marker.header.stamp = 'odom', now
                marker.ns, marker.id, marker.type, marker.action = namespace, marker_id, Marker.SPHERE, Marker.ADD
                marker.pose.position.x, marker.pose.position.y, marker.pose.orientation.w = point[0], point[1], 1.0
                marker.scale.x = marker.scale.y = marker.scale.z = scale
                marker.color.r, marker.color.g, marker.color.b, marker.color.a = *color, 0.9
                markers.markers.append(marker)
        self.marker_pub.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = C3BFController()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
