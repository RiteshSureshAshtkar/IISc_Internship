import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
import math
import jax.numpy as jnp
import cvxpy as cp

np.random.seed(42)

# Global configuration
SENSING_RANGE = 1.5  # Uniform sensing range for all agents
N_AGENTS = 5

class NavigationMath:
    def __init__(self, K1=1.5, K2=1.0, alpha=5.0):
        self.K1 = K1
        self.K2 = K2
        self.alpha = alpha

    def nav_vectors(self, pos, goal, vavg, speed):
        g = goal - pos
        d = float(jnp.linalg.norm(g))
        gdir = jnp.array([0.0, 0.0]) if d < 1e-6 else g / d
        vnorm = float(jnp.linalg.norm(vavg))
        vdir = jnp.array([1.0, 0.0]) if vnorm < 1e-6 else vavg / speed
        dot_val = float(jnp.clip(jnp.dot(gdir, vdir), -1.0, 1.0))
        ang = math.acos(dot_val)
        return gdir * d, d, gdir, vdir, ang

    def solve_qp(self, gvec, gdir, vavg, vdir, v_l, speed, ang, yaw, dist):
        s_reg = max(speed, 1.0)
        G = jnp.array([[jnp.cos(yaw), -s_reg * jnp.sin(yaw)], 
                       [jnp.sin(yaw),  s_reg * jnp.cos(yaw)]])
        Ginv = np.linalg.inv(np.array(G, float))
        xi_p = np.array(gvec)
        xi_v = (np.array(v_l) - np.array(vavg)) + self.K1 * xi_p
        ades = (-self.K1 * xi_p) + (self.K1 * (np.array(v_l) - np.array(vavg))) + (self.K2 * xi_v)
        u_nom = Ginv @ ades
        P = jnp.eye(2) - jnp.outer(vdir, vdir)
        A = -np.array(gdir.reshape(1, 2)) @ (np.array(P) @ np.array(G)) / speed
        B = -0.5
        H = cp.Constant(np.diag([1.0, 1.0]))
        F = -np.array(u_nom)
        u = cp.Variable(2)
        prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(u, H) + F @ u), [A @ u <= B])
        try:
            prob.solve(solver=cp.OSQP, warm_start=True, verbose=False, polish=False)
            return (u.value, u_nom) if u.value is not None else (None, u_nom)
        except: 
            return None, u_nom

class DecentralizedConnectivityEstimator:
    def __init__(self, agent_id, num_agents):
        self.id = agent_id
        self.sigma = 5.0
        self.range = SENSING_RANGE  # Uniform sensing range
        
        self.Kp = 10.0; self.Ki = 2.0; self.gamma = 10.0
        self.k1 = 5.0; self.k2 = 1.0; self.k3 = 5.0; self.k4 = 0.0001
        self.v = np.random.uniform(-1.0, 1.0)
        self.z1 = 0.0; self.w1 = 0.0; self.z2 = 0.0; self.w2 = 0.0

    def update_dynamics(self, my_pos, neighbor_data, dt):
        sub_steps = 20
        internal_dt = dt / sub_steps
        final_grad = np.zeros(2)
        TARGET_DIST = 1.0
        
        for _ in range(sub_steps):
            sum_cons_1 = 0.0; sum_int_1 = 0.0; sum_cons_2 = 0.0; sum_int_2 = 0.0
            sum_laplacian = 0.0; current_grad = np.zeros(2)
            
            for n in neighbor_data:
                diff_p = my_pos - n['pos']
                dist = np.linalg.norm(diff_p)
                
                if dist <= self.range:
                    numerator = (dist - TARGET_DIST)**2
                    a_ij = np.exp(-numerator / (2 * self.sigma**2))
                    
                    sum_cons_1 += (self.z1 - n['z1']); sum_int_1 += (self.w1 - n['w1'])
                    sum_cons_2 += (self.z2 - n['z2']); sum_int_2 += (self.w2 - n['w2'])
                    sum_laplacian += a_ij * (self.v - n['v'])
                    
                    sensitivity = (self.v - n['v'])**2

                    direction = ((dist - TARGET_DIST) / (self.sigma**2)) * (diff_p / dist)
                    current_grad += -a_ij * sensitivity * direction

            dz1 = self.gamma*(self.v - self.z1) - self.Kp*sum_cons_1 + self.Ki*sum_int_1
            dw1 = -self.Ki * sum_cons_1
            dz2 = self.gamma*(self.v**2 - self.z2) - self.Kp*sum_cons_2 + self.Ki*sum_int_2
            dw2 = -self.Ki * sum_cons_2
            dv = -self.k1*self.z1 - self.k2*sum_laplacian - self.k3*(self.z2 - 1.0)*self.v - self.k4*self.v
            
            self.z1 += dz1 * internal_dt; self.w1 += dw1 * internal_dt
            self.z2 += dz2 * internal_dt; self.w2 += dw2 * internal_dt
            self.v += dv * internal_dt; final_grad = current_grad
            
        est_rho2 = (self.k3 / self.k2) * (1.0 - self.z2)
        return est_rho2, final_grad

    def get_packet(self, my_pos):
        return {'pos': my_pos, 'v': self.v, 'z1': self.z1, 'w1': self.w1, 'z2': self.z2, 'w2': self.w2}

class HomogeneousAgent:
    def __init__(self, agent_id, start_pos, num_agents):
        self.id = agent_id
        self.pos = np.array(start_pos)
        self.num_agents = num_agents
        self.yaw = 0.0
        self.velocity = np.array([0.0, 0.0])
        self.estimator = DecentralizedConnectivityEstimator(agent_id, num_agents)
        self.nav = NavigationMath(K1=2.0, K2=1.0, alpha=5.0)

    def compute_control(self, neighbors, dt):
        est_rho, grad_conn = self.estimator.update_dynamics(self.pos, neighbors, dt)
        
        TARGET_RHO = 5.0
        # If connectivity is below target, move along the gradient to improve it
        if est_rho < TARGET_RHO and np.linalg.norm(grad_conn) > 1e-6:
            goal = self.pos + (grad_conn / np.linalg.norm(grad_conn)) * 2.0
        else:
            goal = self.pos
        
        speed = max(float(np.linalg.norm(self.velocity)), 0.1)
        gvec, dist, gdir, vdir, ang = self.nav.nav_vectors(self.pos, goal, self.velocity, speed)
        u_safe, u_nom = self.nav.solve_qp(gvec, gdir, self.velocity, vdir, np.array([0.,0.]), speed, ang, self.yaw, dist)
        u_final = u_safe if u_safe is not None else u_nom
        
        v_cmd = float(u_final[0]) * dt + np.linalg.norm(self.velocity)
        w_cmd = float(u_final[1])
        
        v_cmd = np.clip(v_cmd, -1.0, 1.0)
        self.yaw += w_cmd * dt
        self.yaw = math.atan2(math.sin(self.yaw), math.cos(self.yaw))
        
        vel_vector = np.array([v_cmd * math.cos(self.yaw), v_cmd * math.sin(self.yaw)])
        self.velocity = vel_vector
        return vel_vector

def run_live_simulation():
    starts = [[2.0, -2.0], [1.5, -2.0], [0.5, -1.5], [3.0, -2.5], [3.3, -3.7]]
    agents = [HomogeneousAgent(i, starts[i], N_AGENTS) for i in range(N_AGENTS)]
    dt = 0.05
    run_steps = 3500
    
    # Store history for drawing trails
    history_x = [[] for _ in range(N_AGENTS)]
    history_y = [[] for _ in range(N_AGENTS)]

    # Setup interactive plot
    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 8))
    
    print(f"Starting Live Simulation with {N_AGENTS} Homogeneous Agents...")
    
    try:
        for t in range(run_steps):
            # Broadcast network state
            packets = [a.estimator.get_packet(a.pos) for a in agents]
            velocities = []
            
            # Compute control logic for all agents
            for i, agent in enumerate(agents):
                # Filter neighbors within uniform sensing range
                others = [p for j, p in enumerate(packets) if j != i and 
                          np.linalg.norm(agent.pos - p['pos']) <= SENSING_RANGE]
                
                u = agent.compute_control(others, dt)
                velocities.append(u)
                
            # Apply velocities and log history
            for i, agent in enumerate(agents):
                agent.pos += velocities[i] * dt
                history_x[i].append(agent.pos[0])
                history_y[i].append(agent.pos[1])
            
            # --- UPDATE PLOT EVERY 5 STEPS TO KEEP IT SMOOTH ---
            if t % 5 == 0:
                ax.cla() # Clear axis for next frame
                
                # Keep fixed axes bounds so the graph doesn't jump wildly
                ax.set_xlim(-1, 5)
                ax.set_ylim(-5, 1)
                ax.set_aspect('equal')
                ax.set_title(f"Live Swarm Connectivity (Time: {t*dt:.2f}s)")
                ax.grid(True, linestyle='--', alpha=0.5)

                cpos = np.array([a.pos for a in agents])
                
                # Plot communication links (Edges)
                for u in range(N_AGENTS):
                    for v in range(u+1, N_AGENTS):
                        dist = np.linalg.norm(cpos[u] - cpos[v])
                        if dist <= SENSING_RANGE:
                            ax.plot([cpos[u,0], cpos[v,0]], [cpos[u,1], cpos[v,1]], 
                                    color='black', linestyle='-', linewidth=1.5, alpha=0.6)
                
                # Plot Trajectories
                for i in range(N_AGENTS):
                    ax.plot(history_x[i], history_y[i], color='gray', alpha=0.3, linewidth=1)
                
                # Plot Agents
                ax.scatter(cpos[:, 0], cpos[:, 1], color='#00BCD4', s=400, edgecolors='black', linewidth=1.5, zorder=10)
                
                # Label Agents
                for i in range(N_AGENTS):
                    ax.text(cpos[i, 0], cpos[i, 1], str(i+1), color='black', ha='center', va='center', fontweight='bold', zorder=11)
                
                plt.pause(0.01) # Pause to render frame
                
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user.")
        
    plt.ioff() # Turn off interactive mode
    plt.show() # Keep the final frame open

if __name__ == "__main__":
    run_live_simulation()