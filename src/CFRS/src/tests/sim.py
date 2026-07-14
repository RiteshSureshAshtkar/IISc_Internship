import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

class ReferenceGovernor:
    def __init__(self):
        self.T             = 15.0
        self.theta_max_deg = 10.0
        theta_rad          = np.radians(self.theta_max_deg)
        self.cos_low       = np.cos(theta_rad)
        self.cos_high      = np.cos(theta_rad / 3.0)
        self.alpha_low     = 10.0
        self.gamma_high    = 25.0
        self.epsilon       = 1.0
        self.k_track       = 3.0

    def get_actual_target(self, t):
        if t < 5.0:
            d = np.array([1.0, 0.0])
        elif t < 10.0:
            d = np.array([0.0, 1.0])
        else:
            d = np.array([-1.0, 0.0])
        return d / np.linalg.norm(d)

    def solve_qp_u(self, v, d_v):
        norm_v = np.linalg.norm(v)
        if norm_v < 1e-6:
            v_safe, norm_v = np.array([1.0, 0.0]), 1.0
        else:
            v_safe = v
        v_hat    = v_safe / norm_v
        h_low    = np.dot(v_hat, d_v) - self.cos_low
        I        = np.eye(2)
        vvT      = np.outer(v_safe, v_safe)
        dvhat_dv = (I * norm_v - vvT / norm_v) / (norm_v**2)
        grad_h_v = dvhat_dv.T @ d_v

        def objective(u):  return 0.5 * np.dot(u, u)
        def constraint(u): return (np.dot(v_hat, d_v) + self.alpha_low * h_low) - np.dot(-grad_h_v, u)

        res   = minimize(objective, np.zeros(2), constraints={'type':'ineq','fun':constraint}, method='SLSQP', tol=1e-4)
        u_opt = res.x if res.success else np.zeros(2)
        return u_opt, grad_h_v, h_low

    def solve_qp_w(self, v, d_v, u_star, grad_h_v, d_actual):
        norm_v = np.linalg.norm(v)
        if norm_v < 1e-6:
            v_safe, norm_v = np.array([1.0, 0.0]), 1.0
        else:
            v_safe = v
        v_hat  = v_safe / norm_v
        h_high = np.dot(v_hat, d_v) - self.cos_high
        rhs    = -np.dot(grad_h_v, u_star) - self.gamma_high * (h_high - self.epsilon)
        w_des  = self.k_track * (d_actual - d_v)

        def objective(w):  diff = w - w_des; return 0.5 * np.dot(diff, diff)
        def constraint(w): return rhs - np.dot(-v_hat, w)

        res   = minimize(objective, w_des, constraints={'type':'ineq','fun':constraint}, method='SLSQP', tol=1e-4)
        w_opt = res.x if res.success else np.zeros(2)
        return w_opt, h_high

    def dynamics(self, t, state):
        x, v, d_v  = state[0:2], state[2:4], state[4:6]
        d_actual    = self.get_actual_target(t)
        u, grad, _  = self.solve_qp_u(v, d_v)
        w, _        = self.solve_qp_w(v, d_v, u, grad, d_actual)
        return np.concatenate([v, u, w])


sim    = ReferenceGovernor()
state0 = np.concatenate([np.array([0.0, 0.0]),
                         np.array([1.0, 0.0]),
                         np.array([1.0, 0.0])])

# --- Solve ODE first ---
t_eval = np.arange(0, sim.T, 0.01)
sol    = solve_ivp(sim.dynamics, [0, sim.T], state0, method='RK45', t_eval=t_eval)

# --- Strict 2x2 equal grid ---
plt.style.use('dark_background')
fig, axes = plt.subplots(2, 2, figsize=(12, 12))
fig.subplots_adjust(hspace=0.3, wspace=0.3)

ax1 = axes[0, 0]   # top-left:     Trajectory
ax2 = axes[0, 1]   # top-right:    Direction circle
ax3 = axes[1, 0]   # bottom-left:  h_low
ax4 = axes[1, 1]   # bottom-right: h_high

# --- ax1: Trajectory ---
ax1.set_xlim(-5, 8); ax1.set_ylim(-1, 12)
ax1.set_aspect('equal')
ax1.set_title('Trajectory', color='w')
ax1.set_xlabel('x', color='w'); ax1.set_ylabel('y', color='w')
ax1.grid(True, color='gray', linestyle='--', alpha=0.3)

traj_line,  = ax1.plot([], [], color='yellow', linewidth=1.5, alpha=0.8)
agent_dot,  = ax1.plot([], [], 'o', color='cyan',    markersize=10)
pit_dot,    = ax1.plot([], [], 's', color='magenta', markersize=9)
virt_dot,   = ax1.plot([], [], '^', color='orange',  markersize=9)
time_text   = ax1.text(0.02, 0.96, '', transform=ax1.transAxes,
                        color='white', fontsize=9, va='top')

# --- ax2: Direction circle ---
ax2.set_xlim(-1.4, 1.4); ax2.set_ylim(-1.4, 1.4)
ax2.set_aspect('equal')
ax2.set_title('Direction Vectors', color='w')
ax2.set_xlabel('x', color='w'); ax2.set_ylabel('y', color='w')
ax2.add_patch(plt.Circle((0, 0), 1.0, color='gray', fill=False, linestyle='--', linewidth=1))
ax2.axhline(0, color='gray', linewidth=0.5, alpha=0.4)
ax2.axvline(0, color='gray', linewidth=0.5, alpha=0.4)
ax2.grid(True, alpha=0.15)

v_arrow,    = ax2.plot([], [], color='cyan',    linewidth=2.5)
dv_arrow,   = ax2.plot([], [], color='orange',  linewidth=2.5)
dact_arrow, = ax2.plot([], [], color='magenta', linewidth=2.5)
v_tip,      = ax2.plot([], [], 'o', color='cyan',    markersize=8, zorder=5)
dv_tip,     = ax2.plot([], [], 'o', color='orange',  markersize=8, zorder=5)
dact_tip,   = ax2.plot([], [], 'o', color='magenta', markersize=8, zorder=5)

# --- ax3: h_low ---
ax3.set_title('h_low', color='w')
ax3.set_xlabel('Time (s)', color='w'); ax3.set_ylabel('h', color='w')
ax3.axhline(0, color='w', linestyle='--', linewidth=1)
ax3.set_xlim(0, sim.T)
ax3.grid(True, alpha=0.2)
hlow_line,  = ax3.plot([], [], 'g-', linewidth=2)

# --- ax4: h_high ---
ax4.set_title('h_high', color='w')
ax4.set_xlabel('Time (s)', color='w'); ax4.set_ylabel('h', color='w')
ax4.axhline(0, color='w', linestyle='--', linewidth=1)
ax4.set_xlim(0, sim.T)
ax4.grid(True, alpha=0.2)
hhigh_line, = ax4.plot([], [], 'c-', linewidth=2)

# --- Shared legend outside, at bottom of figure ---
from matplotlib.lines import Line2D
legend_handles = [
    Line2D([0],[0], marker='o', color='cyan',    markersize=9, linestyle='None', label='Agent'),
    Line2D([0],[0], marker='s', color='magenta', markersize=9, linestyle='None', label='d_act / PiT'),
    Line2D([0],[0], marker='^', color='orange',  markersize=9, linestyle='None', label='d_v / virtual'),
    Line2D([0],[0], color='cyan',    linewidth=2, label='v (velocity)'),
    Line2D([0],[0], color='orange',  linewidth=2, label='d_v (virtual)'),
    Line2D([0],[0], color='magenta', linewidth=2, label='d_act (actual)'),
    Line2D([0],[0], color='green',   linewidth=2, label='h_low'),
    Line2D([0],[0], color='cyan',    linewidth=2, linestyle='--', label='h_high'),
]
fig.legend(handles=legend_handles, loc='lower center', ncol=4,
           fontsize=9, framealpha=0.2,
           bbox_to_anchor=(0.5, -0.04))

plt.ion()
plt.show()

# --- History ---
x_hist  = []
t_hist  = []
hl_hist = []
hh_hist = []

# --- Animate ---
for k in range(len(sol.t)):
    t   = sol.t[k]
    x   = sol.y[0:2, k]
    v   = sol.y[2:4, k]
    d_v = sol.y[4:6, k]

    d_actual     = sim.get_actual_target(t)
    u, grad, h_l = sim.solve_qp_u(v, d_v)
    w, h_h       = sim.solve_qp_w(v, d_v, u, grad, d_actual)

    x_hist.append(x.copy())
    t_hist.append(t)
    hl_hist.append(h_l)
    hh_hist.append(h_h)
    xs = np.array(x_hist)

    # ax1
    traj_line.set_data(xs[:, 0], xs[:, 1])
    agent_dot.set_data([x[0]], [x[1]])
    pit_dot.set_data([x[0]  + d_actual[0]*0.3], [x[1]  + d_actual[1]*0.3])
    virt_dot.set_data([x[0] + d_v[0]*0.3],      [x[1]  + d_v[1]*0.3])
    time_text.set_text(f't = {t:.2f}s')

    # ax2
    norm_v  = np.linalg.norm(v)
    v_hat   = v / norm_v if norm_v > 1e-6 else np.array([1.0, 0.0])
    norm_dv = np.linalg.norm(d_v)
    dv_hat  = d_v / norm_dv if norm_dv > 1e-6 else d_v

    v_arrow.set_data([0, v_hat[0]],       [0, v_hat[1]])
    dv_arrow.set_data([0, dv_hat[0]],     [0, dv_hat[1]])
    dact_arrow.set_data([0, d_actual[0]], [0, d_actual[1]])
    v_tip.set_data([v_hat[0]],            [v_hat[1]])
    dv_tip.set_data([dv_hat[0]],          [dv_hat[1]])
    dact_tip.set_data([d_actual[0]],      [d_actual[1]])

    # ax3, ax4
    hlow_line.set_data(t_hist,  hl_hist)
    hhigh_line.set_data(t_hist, hh_hist)
    ax3.relim(); ax3.autoscale_view(scalex=False)
    ax4.relim(); ax4.autoscale_view(scalex=False)

    plt.pause(0.001)

plt.ioff()
plt.show()