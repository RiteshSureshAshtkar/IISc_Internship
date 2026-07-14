import numpy as jnp
import numpy as np
import cvxpy as cp
import math
import matplotlib.pyplot as plt

# ========================= NAVIGATION =========================
class NavigationMath:
    def __init__(self, K1=1.0, K2=1.0, alpha=1.0):
        self.K1 = K1
        self.K2 = K2
        self.alpha = alpha
        self.I = np.eye(2)

    def nav_vectors(self, pos, goal, vavg, speed):
        g = goal - pos
        d = float(jnp.linalg.norm(g))
        gdir = jnp.array([0.0, 0.0]) if d < 1e-6 else g / d
        vnorm = float(jnp.linalg.norm(vavg))
        vdir = jnp.array([1.0, 0.0]) if vnorm < 1e-6 else vavg / speed
        ang = math.acos(float(jnp.clip(jnp.dot(gdir, vdir), -1.0, 1.0)))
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
        h = jnp.dot(gdir, vavg) - speed * math.cos(ang)
        P = jnp.eye(2) - jnp.outer(vdir, vdir)
        A = -np.array(gdir.reshape(1, 2)) @ (np.array(P) @ np.array(G)) / speed
        B = -np.array([self.alpha * (1 - math.cos(ang))]) * speed
        H = cp.Constant(np.diag([1.0, 1.0]))
        F = -np.array(u_nom)
        u = cp.Variable(2)
        prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(u, H) + F @ u), [A @ u <= B])
        prob.solve(solver=cp.OSQP, warm_start=True, verbose=False, polish=False)
        u_val = u.value if u.value is not None else u_nom 
        return u_val, u_nom, h, A, B, ades, G, Ginv

# ========================= FORMATION =========================
class FormationMath:
    def __init__(self, N, eta, K_splay=1.0, K_t=4.8):
        self.N = N
        self.eta = eta
        self.K_splay = K_splay  # Gain for the Coulomb potential
        self.K_t = K_t          # Tangential velocity gain

    def compute_p_iT_circ(self, p_i, pos_all, i, p_j, v_j):
        # 1. Radial component
        p_ij = p_j - p_i
        dist_i = np.linalg.norm(p_ij)
        g_ij = p_ij / dist_i if dist_i > 1e-6 else np.zeros(2)
        
        p_iT_a = p_ij - self.eta * g_ij
        
        g_ji = -g_ij 
        
        omega_i = 0.0
        for k in range(self.N):
            if k == i:
                continue
            
            p_kj = p_j - pos_all[k]
            dist_k = np.linalg.norm(p_kj)
            g_jk = -p_kj / dist_k if dist_k > 1e-6 else np.zeros(2)
            
            cross_prod = g_ji[0] * g_jk[1] - g_ji[1] * g_jk[0]
            dot_prod = np.dot(g_ji, g_jk)
            
            denominator = max(1.0 - dot_prod, 1e-6)
            
            omega_i -= self.K_splay * (cross_prod / denominator)
            
        r_i = p_i - p_j
        g_ij_perp = np.array([-r_i[1], r_i[0]]) / dist_i if dist_i > 1e-6 else np.zeros(2)
        V_tan = self.K_t * omega_i * g_ij_perp
        
        p_iT_circ = v_j + p_iT_a + V_tan
        return p_iT_circ

# ========================= SIMULATION =========================
def run_simulation(N=4, eta=3.0, steps=2500, dt=0.05):
    np.random.seed(42)
    pos = np.random.uniform(-5, 5, (N, 2))
    yaw = np.random.uniform(0, 2*np.pi, N)
    speed = np.ones(N) * 0.1
    
    parent_pos = np.array([0.0, 0.0])
    parent_vel = np.array([0.0, 0.0]) 

    nav = NavigationMath(K1=1.5, K2=2.0, alpha=2.0)
    
    form = FormationMath(N, eta)
    
    history = np.zeros((steps, N, 2))
    parent_history = np.zeros((steps, 2))

    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 8))
    theta_circle = np.linspace(0, 2*np.pi, 100)
    
    orbit_line, = ax.plot([], [], 'k--', alpha=0.5)
    parent_line, = ax.plot([], [], 'k:', linewidth=2, alpha=0.5, label='Leader Trajectory')
    parent_marker, = ax.plot([], [], 'kX', markersize=10, label='Parent')
    
    colors = plt.cm.get_cmap('hsv', N+1)
    lines = [ax.plot([], [], color=colors(i), alpha=0.5)[0] for i in range(N)]
    heads = [ax.plot([], [], '^', markersize=12, color=colors(i), markeredgecolor='k')[0] for i in range(N)]
    
    ax.set_xlim(-10, 20)
    ax.set_ylim(-10, 20)
    ax.set_aspect('equal')
    ax.legend(loc='upper left')

    for t in range(steps):
        history[t] = pos
        parent_history[t] = parent_pos
        
        new_speed = np.zeros(N)
        new_yaw = np.zeros(N)
        
        for i in range(N):
            p_iT_circ = form.compute_p_iT_circ(pos[i], pos, i, parent_pos, parent_vel)
            goal = pos[i] + p_iT_circ
            
            vavg = speed[i] * np.array([np.cos(yaw[i]), np.sin(yaw[i])])
            gvec, d, gdir, vdir, ang = nav.nav_vectors(pos[i], goal, vavg, speed[i])
            u_val, *_ = nav.solve_qp(gvec, gdir, vavg, vdir, [0.0, 0.0], speed[i], ang, yaw[i], d)
            
            new_speed[i] = speed[i] + u_val[0] * dt
            new_yaw[i] = yaw[i] + u_val[1] * dt
            pos[i, 0] += new_speed[i] * np.cos(new_yaw[i]) * dt
            pos[i, 1] += new_speed[i] * np.sin(new_yaw[i]) * dt
            
        speed = new_speed
        yaw = new_yaw
        parent_pos += parent_vel * dt
        
        if t % 10 == 0:
            orbit_line.set_data(parent_pos[0] + eta * np.cos(theta_circle), 
                                parent_pos[1] + eta * np.sin(theta_circle))
            parent_line.set_data(parent_history[:t+1, 0], parent_history[:t+1, 1])
            parent_marker.set_data([parent_pos[0]], [parent_pos[1]])
            
            for i in range(N):
                lines[i].set_data(history[:t+1, i, 0], history[:t+1, i, 1])
                heads[i].set_data([pos[i, 0]], [pos[i, 1]])
                
            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(0.001)

    plt.ioff()
    plt.show()

if __name__ == "__main__":
    run_simulation(N=7)