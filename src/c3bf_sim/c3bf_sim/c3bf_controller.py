#!/usr/bin/env python3
"""
C3BF Controller - Fixed: Uses Odom topics instead of model_states
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped, Point
from nav_msgs.msg import Odometry, Path
from visualization_msgs.msg import Marker, MarkerArray
import numpy as np
import math
import socket
import struct
import zlib

class C3BFController(Node):
    def __init__(self):
        super().__init__('c3bf_controller')
        
        # Parameters - TUNED FOR SMOOTH PHYSICAL TRACKING
        self.r_a = 1.5
        self.gamma_cbf = 3.0
        self.dt = 0.02
        self.SENSE = 2.5 * self.r_a
        self.B_INFLATE = 1.5
        self.U_MAX = 2.0
        self.V_MAX = 0.22
        self.OMEGA_MAX = 1.5
        self.kp, self.kv = 0.5, 1.0
        
        self.GAMMA_IG = [1.0, 1.0]
        self.GAMMA_I = [1.0, 1.0]
        self.GAMMA_IH = [0.0, 1.0]
        self.DELTA_BAR = 0.0
        self.ALPHA_BAR = 2.0
        self.GAMMA_KF = 0.0
        self.IS_DD = [True, True]
        
        # Diagonally opposite corners of the arena.  Each goal is the other
        # robot's start position, so the pair performs a position exchange.
        # Arena boundary bounds are x in [0.23, 4.22], y in [0.37, 3.19].
        self.p = np.array([[0.60, 0.60], [3.80, 2.90]], dtype=float)
        self.v = np.zeros((2, 2), dtype=float)
        self.yaw = np.zeros(2)
        self.GOAL = np.array([[3.80, 2.90], [0.60, 0.60]], dtype=float)
        # Opposite passing lanes break the otherwise perfectly symmetric
        # head-on case.  C3BF remains the safety filter for both lane legs.
        self.WAYPOINT = np.array([[1.70, 2.45], [2.70, 1.05]], dtype=float)
        self.waypoint_reached = [False, False]
        
        self.u_last_norm = np.zeros(2)
        self.min_dist = float('inf')
        
        # UDP Broadcast parameters (for receiver.py visualizer)
        self.declare_parameter('udp_ip', '127.0.0.1')
        self.udp_ip = self.get_parameter('udp_ip').get_parameter_value().string_value
        self.udp_port = 5005
        
        try:
            self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        except Exception as e:
            self.get_logger().error(f"Failed to create UDP socket: {e}")
            self.udp_sock = None
        
        # Publishers
        self.cmd_pub = [
            self.create_publisher(Twist, '/TB3_1/cmd_vel', 10),
            self.create_publisher(Twist, '/TB3_2/cmd_vel', 10)
        ]
        self.path_pub = [
            self.create_publisher(Path, '/TB3_1/path', 10),
            self.create_publisher(Path, '/TB3_2/path', 10)
        ]
        self.marker_pub = self.create_publisher(MarkerArray, '/c3bf_markers', 10)
        
        # Subscribe to individual Odometry topics (More reliable!)
        self.create_subscription(Odometry, '/TB3_1/odom', lambda msg: self.odom_callback(0, msg), 10)
        self.create_subscription(Odometry, '/TB3_2/odom', lambda msg: self.odom_callback(1, msg), 10)
        
        # Timers
        self.create_timer(self.dt, self.control_loop)
        self.create_timer(0.1, self.publish_viz)
        
        self.paths = [[], []]
        self.received_state = [False, False]
        self.goal_tolerance = 0.05
        
        self.get_logger().info('C3BF Controller Started - Using Odom Topics!')
        
    def odom_callback(self, i, msg):
        # Update position
        self.p[i, 0] = msg.pose.pose.position.x
        self.p[i, 1] = msg.pose.pose.position.y
        
        # Update yaw (orientation)
        q = msg.pose.pose.orientation
        self.yaw[i] = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 
                                 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        
        # Update velocity (from twist) - Project local velocity to global frame
        lin_vel = msg.twist.twist.linear.x
        self.v[i, 0] = lin_vel * math.cos(self.yaw[i])
        self.v[i, 1] = lin_vel * math.sin(self.yaw[i])
        
        self.received_state[i] = True

    def eff_gain(self, i):
        if not self.IS_DD[i]: return np.eye(2)
        beta = np.linalg.norm(self.v[i])
        d = self.yaw[i]
        R = np.array([[math.cos(d), -math.sin(d)], [math.sin(d), math.cos(d)]])
        return R @ np.diag([1.0, max(0.1, beta)]) @ R.T

    def c3bf_accel(self, i):
        k = 1 - i
        target = self.GOAL[i] if self.waypoint_reached[i] else self.WAYPOINT[i]
        u_nom = self.kp * (target - self.p[i]) - self.kv * self.v[i]
        M = self.eff_gain(i)
        
        p_ik = self.p[k] - self.p[i]
        v_ik = self.v[k] - self.v[i]
        pn = np.linalg.norm(p_ik)
        vn = np.linalg.norm(v_ik)
        
        if pn > self.SENSE: return u_nom, 0.0
        # Emergency brake if a state estimate enters the protected radius.
        if pn <= self.r_a: return -self.v[i] / self.dt, -1.0
        if vn < 1e-6: return u_nom, 0.0
        
        sq = math.sqrt(max(1e-6, pn**2 - self.r_a**2))
        b = p_ik @ v_ik + vn * sq
        p_ib = p_ik + (sq / vn) * v_ik
        pib_n = np.linalg.norm(p_ib)
        
        L_f_b = vn**2 + vn * (p_ik @ v_ik) / sq
        
        Bp = self.B_INFLATE * np.linalg.norm(self.p[i])
        Bv = self.B_INFLATE * np.linalg.norm(self.v[i])
        uk = self.u_last_norm[k]
        Gih, Gig, Gi = self.GAMMA_IH[i], self.GAMMA_IG[i], self.GAMMA_I[i]
        
        DIST = (self.GAMMA_KF * math.sqrt(pn**2 + vn**2) * pib_n +
                self.DELTA_BAR * pib_n +
                self.ALPHA_BAR * uk * pib_n +
                Gih * uk * math.sqrt(pn**2 + vn**2) * pib_n +
                (Gih + 1.0) * (Bp + Bv) * uk * pib_n)
        
        Lp_f_b = L_f_b - DIST
        denom = max(1e-6, Gi / (Gig * (Bp + Bv + 1e-6)) * pib_n**2)
        s_max = (Lp_f_b + self.gamma_cbf * b) / denom
        s_ref = (p_ib @ u_nom) / (pib_n**2 + 1e-6)
        
        S = min(0.0, s_max)
        s = min(s_ref, S)
        
        v_dot = M @ p_ib * s
        return v_dot, b

    def control_loop(self):
        # Do not issue a command until both real odometry streams are ready.
        if not all(self.received_state):
            return

        self.broadcast_udp()
            
        for i in range(2):
            if (not self.waypoint_reached[i] and
                    np.linalg.norm(self.WAYPOINT[i] - self.p[i]) < self.goal_tolerance):
                self.waypoint_reached[i] = True
                self.get_logger().info(f'TB3_{i + 1} reached its passing waypoint')

            if np.linalg.norm(self.GOAL[i] - self.p[i]) < self.goal_tolerance:
                self.v[i] = np.zeros(2)
                cmd = Twist()
                self.cmd_pub[i].publish(cmd)
                continue

            v_dot, b = self.c3bf_accel(i)
            v_dot = np.clip(v_dot, -self.U_MAX, self.U_MAX)
            self.u_last_norm[i] = np.linalg.norm(v_dot)
            
            # Update internal velocity state
            self.v[i] += self.dt * v_dot
            self.v[i] = np.clip(self.v[i], -self.V_MAX, self.V_MAX)
            
            v_mag = np.linalg.norm(self.v[i])
            
            # Bidirectional Tracking Logic
            if v_mag > 0.01:
                desired_yaw = math.atan2(self.v[i, 1], self.v[i, 0])
                err = desired_yaw - self.yaw[i]
                
                while err > math.pi: err -= 2*math.pi
                while err < -math.pi: err += 2*math.pi
                
                is_reverse = False
                if err > math.pi / 2:
                    err -= math.pi
                    is_reverse = True
                elif err < -math.pi / 2:
                    err += math.pi
                    is_reverse = True
                    
                omega = 3.0 * err
                linear_vel = v_mag * math.cos(err)
                
                if is_reverse:
                    linear_vel = -linear_vel
                    
                linear_vel = float(np.clip(linear_vel, -self.V_MAX, self.V_MAX))
                omega = float(np.clip(omega, -self.OMEGA_MAX, self.OMEGA_MAX))
            else:
                linear_vel = 0.0
                omega = 0.0
                
            cmd = Twist()
            cmd.linear.x = linear_vel
            cmd.angular.z = omega
            self.cmd_pub[i].publish(cmd)
            
        for i in range(2):
            self.paths[i].append((self.p[i, 0], self.p[i, 1]))
            
        dist = np.linalg.norm(self.p[0] - self.p[1])
        self.min_dist = min(self.min_dist, dist)
        if dist < self.r_a:
            self.get_logger().error(f'COLLISION! dist={dist:.2f}')
            
        self.get_logger().info(f'Dist: {dist:.2f}, Min: {self.min_dist:.2f}', throttle_duration_sec=1.0)

    def publish_viz(self):
        if not all(self.received_state): return
        
        markers = MarkerArray()
        colors = [(0.1, 0.37, 0.66), (0.78, 0.11, 0.15)]
        
        for i in range(2):
            if len(self.paths[i]) > 1:
                path_msg = Path()
                path_msg.header.frame_id = 'odom'
                path_msg.header.stamp = self.get_clock().now().to_msg()
                for x, y in self.paths[i]:
                    pose = PoseStamped()
                    pose.header.frame_id = 'odom'
                    pose.pose.position.x = x
                    pose.pose.position.y = y
                    path_msg.poses.append(pose)
                self.path_pub[i].publish(path_msg)
                
        for i, goal in enumerate(self.GOAL):
            m = Marker()
            m.header.frame_id = 'odom'
            m.ns = 'goals'; m.id = i
            m.type = Marker.SPHERE; m.action = Marker.ADD
            m.pose.position.x = goal[0]; m.pose.position.y = goal[1]
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.2
            m.color.r = colors[i][0]; m.color.g = colors[i][1]; m.color.b = colors[i][2]; m.color.a = 0.8
            markers.markers.append(m)

        # Yellow markers show the opposite-side passing lanes used to avoid
        # the symmetric head-on braking solution.
        for i, waypoint in enumerate(self.WAYPOINT):
            m = Marker()
            m.header.frame_id = 'odom'
            m.ns = 'passing_waypoints'; m.id = i + 10
            m.type = Marker.SPHERE; m.action = Marker.ADD
            m.pose.position.x = waypoint[0]; m.pose.position.y = waypoint[1]
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.12
            m.color.r = 1.0; m.color.g = 0.8; m.color.b = 0.0; m.color.a = 0.9
            markers.markers.append(m)

        # Add robot position markers (dots)
        for i in range(2):
            m = Marker()
            m.header.frame_id = 'odom'
            m.ns = 'robots'
            m.id = i + 100  # Use different ID range
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = self.p[i, 0]
            m.pose.position.y = self.p[i, 1]
            m.pose.position.z = 0.1
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.15
            m.color.r = colors[i][0]
            m.color.g = colors[i][1]
            m.color.b = colors[i][2]
            m.color.a = 1.0
            markers.markers.append(m)            
        pik = self.p[1] - self.p[0]
        pn = np.linalg.norm(pik)
        if pn > self.r_a:
            ang = math.atan2(pik[1], pik[0])
            phi = math.asin(min(1.0, self.r_a / pn))
            radius = math.sqrt(max(0.01, pn**2 - self.r_a**2))
            
            m = Marker()
            m.header.frame_id = 'odom'
            m.ns = 'cone'; m.id = 30
            m.type = Marker.TRIANGLE_LIST; m.action = Marker.ADD
            m.scale.x = 1.0; m.scale.y = 1.0; m.scale.z = 1.0
            m.color.r = 0.85; m.color.g = 0.2; m.color.b = 0.17; m.color.a = 0.15
            
            pts = []
            pts.append(Point(x=self.p[0,0], y=self.p[0,1], z=0.0))
            pts.append(Point(x=self.p[0,0] + radius * math.cos(ang - phi),
                            y=self.p[0,1] + radius * math.sin(ang - phi), z=0.0))
            pts.append(Point(x=self.p[0,0] + radius * math.cos(ang + phi),
                            y=self.p[0,1] + radius * math.sin(ang + phi), z=0.0))
            m.points = pts
            markers.markers.append(m)
            
        self.marker_pub.publish(markers)
        
    def broadcast_udp(self):
        if not self.udp_sock: return
        try:
            state = 1  # 1 = SPLAY/nom
            count = 2
            payload = struct.pack('<II', state, count)
            # Send coordinates for TB3_1 (ID 1) and TB3_2 (ID 2)
            payload += struct.pack('<Iff', 1, float(self.p[0, 0]), float(self.p[0, 1]))
            payload += struct.pack('<Iff', 2, float(self.p[1, 0]), float(self.p[1, 1]))
            crc = zlib.crc32(payload) & 0xFFFFFFFF
            packet = payload + struct.pack('<I', crc)
            self.udp_sock.sendto(packet, (self.udp_ip, self.udp_port))
        except Exception as e:
            self.get_logger().error(f"UDP send failed: {e}", throttle_duration_sec=5.0)

def main(args=None):
    rclpy.init(args=args)
    node = C3BFController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
