import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import math
import cvxpy as cp
import jax.numpy as jnp
from matplotlib.patches import Wedge

ARENA_SIZE = 260.0
DT = 0.05
MAX_V = 20.0
ROBOT_RADIUS = 6.0
SAFETY_MARGIN = 4.0
R_LOCAL_VICINITY = 80.0

INIT_LEADERS = np.array([[-117.051, -26.438], [117.051, 26.438]])
INIT_FOLLOWERS_POS = np.array([[-168.969, 2.092], [-65.134, -54.969], [144.102, 79.142], [90.000, -26.265]])
M_GROUPED = [-3.2956, 0.6723, -0.7955, 2.2792, -0.3644, 1.3995, -2.1584, -0.0655]
FORMATIONS = [(-1, -2, 0), (-1, -2, 1), (-2, -1, 2), (-2, -1, 3)]

OBSTACLES = [
    (np.array([100.0, 85.0]), 10.0),
    (np.array([-50.0, 0.0]), 15.0),
    (np.array([20.0, -40.0]), 12.0),
    (np.array([120.0, -10.0]), 20.0)
]

def get_geo_alpha(M, eta1, rs):
    term = np.sin(np.pi / M) - (rs / (2 * eta1))
    return max(0.01, min(0.99, term / (1 + term)))

def get_lambda(M, eta_prev, alpha):
    return eta_prev * (2 * np.sin(np.pi / M) + alpha)

def draw_lens(ax, p1, p2, r, color):
    d = np.linalg.norm(p1 - p2)
    if d >= 2*r or d == 0: return
    theta = np.arccos(d / (2 * r))
    phi = np.arctan2(p2[1] - p1[1], p2[0] - p1[0])
    t1 = np.linspace(phi - theta, phi + theta, 50)
    arc1 = p1 + r * np.c_[np.cos(t1), np.sin(t1)]
    t2 = np.linspace(phi + np.pi - theta, phi + np.pi + theta, 50)
    arc2 = p2 + r * np.c_[np.cos(t2), np.sin(t2)]
    poly_pts = np.vstack([arc1, arc2])
    ax.add_patch(plt.Polygon(poly_pts, facecolor=color, edgecolor='none', alpha=0.15, zorder=1))

class NavigationMath:
    def __init__(self, K1=1.0, K2=1.0, alpha=1.0):
        self.K1, self.K2, self.alpha = K1, K2, alpha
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
        u = cp.Variable(2)
        cp.Problem(cp.Minimize(0.5 * cp.quad_form(u, cp.Constant(np.diag([1.0, 1.0]))) - np.array(u_nom) @ u),
                   [A @ u <= B]).solve(solver=cp.OSQP, warm_start=True, verbose=False, polish=False)
        return u, u_nom

class Agent:
    def __init__(self, pos):
        self.pos = np.array(pos, dtype=float)
        self.vel = np.zeros(2)
        self.yaw = 0.0
        self.goal = None

def fgoal(fi, agents):
    a1, a2, _ = FORMATIONS[fi]
    p1 = agents[-a1 - 1].pos if a1 < 0 else agents[a1 + 2].pos
    p2 = agents[-a2 - 1].pos if a2 < 0 else agents[a2 + 2].pos
    m1, m2 = M_GROUPED[2 * fi], M_GROUPED[2 * fi + 1]
    e1, e2 = p1 - agents[fi + 2].pos, p2 - agents[fi + 2].pos
    d = max(abs(m1 - m2), 1e-3) * np.sign(m1 - m2 + 1e-6)
    A1, A2 = (m1 * e1[0] - e1[1]) / d, (-m2 * e2[0] + e2[1]) / d
    return agents[fi + 2].pos + np.array([A1 + A2, m2 * A1 + m1 * A2])

def get_safe_target(agent, nominal_goal, agents, obstacles):
    p_iT = nominal_goal - agent.pos
    dist_target = np.linalg.norm(p_iT)
    if dist_target < 1e-4: return nominal_goal, []
    
    phi_nom = np.arctan2(p_iT[1], p_iT[0])
    raw_intervals = []
    
    def add_cone(p_ij, r_ic):
        d = np.linalg.norm(p_ij)
        if d > R_LOCAL_VICINITY or d < 1e-4: return
        ratio = min(r_ic / d, 0.999)
        beta = np.arcsin(ratio)
        psi = np.arctan2(p_ij[1], p_ij[0])
        raw_intervals.append((psi - beta, psi + beta))

    for obs in agents:
        if obs is agent: continue
        add_cone(obs.pos - agent.pos, ROBOT_RADIUS * 2 + SAFETY_MARGIN)
        
    for obs_pos, obs_r in obstacles:
        add_cone(obs_pos - agent.pos, ROBOT_RADIUS + obs_r + SAFETY_MARGIN)

    if not raw_intervals: return nominal_goal, []
    
    extended = [(s + o, e + o) for s, e in raw_intervals for o in [-2*np.pi, 0, 2*np.pi]]
    extended.sort(key=lambda x: x[0])
    
    merged = [extended[0]]
    for s, e in extended[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
            
    is_blocked = any(s <= phi_nom <= e for s, e in merged)

    viz_cones = []
    for s, e in raw_intervals:
        sn, en = (s + np.pi) % (2*np.pi) - np.pi, (e + np.pi) % (2*np.pi) - np.pi
        if sn > en: viz_cones.extend([(sn, np.pi), (-np.pi, en)])
        else: viz_cones.append((sn, en))
            
    if not is_blocked: return nominal_goal, viz_cones

    best_diff, best_phi = float('inf'), phi_nom
    for s, e in merged:
        for c in [s, e]:
            diff = abs(np.arctan2(np.sin(c - phi_nom), np.cos(c - phi_nom)))
            if diff < best_diff: best_diff, best_phi = diff, c

    for s, e in merged:
        if abs(best_phi - s) < 1e-5: best_phi -= 0.15; break
        if abs(best_phi - e) < 1e-5: best_phi += 0.15; break

    best_phi = (best_phi + np.pi) % (2*np.pi) - np.pi
    return agent.pos + np.array([np.cos(best_phi), np.sin(best_phi)]) * dist_target, viz_cones

def control_loop():
    global current_active
    active_goals, viz_data = [], {'cones': [], 'lines': []}
    
    for i in range(2, len(agents)):
        nominal_goal = fgoal(i - 2, agents)
        agents[i].goal, blocked_intervals = get_safe_target(agents[i], nominal_goal, agents, OBSTACLES)
        
        if i > current_active:
            agents[i].vel = np.zeros(2)
            active_goals.append(agents[i].goal)
            continue
        if i < current_active: continue

        active_goals.append(agents[i].goal)
        for s, e in blocked_intervals: viz_data['cones'].append((agents[i].pos.copy(), s, e))
        viz_data['lines'].append((agents[i].pos.copy(), nominal_goal.copy(), agents[i].goal.copy()))
        
        vavg = agents[i].vel
        speed = max(float(np.linalg.norm(vavg)), 1e-3)
        gvec, dist, gdir, vdir, ang = nav.nav_vectors(agents[i].pos, agents[i].goal, vavg, speed)
        
        if dist < 2.0:
            agents[i].vel = np.zeros(2)
            if current_active > 2: current_active -= 1
            continue

        u, u_nom = nav.solve_qp(gvec, gdir, vavg, vdir, np.zeros(2), speed, ang, agents[i].yaw, dist)
        u_cmd = u.value if u is not None and u.value is not None else u_nom
            
        new_speed = np.clip(speed + float(u_cmd[0]) * DT, -MAX_V, MAX_V)
        new_yaw = agents[i].yaw + float(u_cmd[1]) * DT
        agents[i].vel = np.array([np.cos(new_yaw), np.sin(new_yaw)]) * new_speed
        agents[i].pos += agents[i].vel * DT
        agents[i].yaw = new_yaw

    return active_goals, viz_data

agents = [Agent(INIT_LEADERS[0]), Agent(INIT_LEADERS[1])] + [Agent(p) for p in INIT_FOLLOWERS_POS]
nav = NavigationMath(K1=1.07, K2=1.2, alpha=5.0)
current_active = len(agents) - 1

plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(10, 10))
ax.set(xlim=(-ARENA_SIZE, ARENA_SIZE), ylim=(-ARENA_SIZE, ARENA_SIZE), aspect='equal')
ax.axis('off')

# --- Static Geometric Visualizations ---
center = (INIT_LEADERS[0] + INIT_LEADERS[1]) / 2.0
eta1 = np.linalg.norm(INIT_LEADERS[0] - center)
rs_budget = ROBOT_RADIUS * 2 + SAFETY_MARGIN
geo_alpha = get_geo_alpha(2, eta1, rs_budget)
eta2 = eta1 * geo_alpha
lam_2 = get_lambda(2, eta1, geo_alpha)

ax.add_patch(plt.Circle(center, eta1, color='#555555', fill=False, linestyle='--', alpha=0.6, zorder=1))
ax.add_patch(plt.Circle(INIT_LEADERS[0], eta2, color='#457b9d', fill=False, linestyle='--', alpha=0.5, zorder=1))
ax.add_patch(plt.Circle(INIT_LEADERS[1], eta2, color='#457b9d', fill=False, linestyle='--', alpha=0.5, zorder=1))
ax.add_patch(plt.Circle(INIT_LEADERS[0], lam_2, color='#e63946', fill=False, linestyle=':', alpha=0.3, linewidth=1.5, zorder=1))
ax.add_patch(plt.Circle(INIT_LEADERS[1], lam_2, color='#e63946', fill=False, linestyle=':', alpha=0.3, linewidth=1.5, zorder=1))
draw_lens(ax, INIT_LEADERS[0], INIT_LEADERS[1], lam_2, '#f9e5b5')

for obs_pos, obs_r in OBSTACLES:
    ax.add_patch(plt.Circle(obs_pos, obs_r, color='#d62828', alpha=0.6, zorder=2))
    ax.add_patch(plt.Circle(obs_pos, obs_r + rs_budget, color='#d62828', fill=False, linestyle='--', alpha=0.3, zorder=2))

scat = ax.scatter([a.pos[0] for a in agents], [a.pos[1] for a in agents], c=['#fca311']*2 + ['#4cc9f0']*4, s=80, edgecolors='black', zorder=5)
goals_scat = ax.scatter([], [], c='#2a9d8f', marker='*', s=150, zorder=4)

dynamic_patches = []

def animate(frame):
    global dynamic_patches
    for p in dynamic_patches: p.remove()
    dynamic_patches.clear()
    
    active_goals, viz_data = control_loop()
    
    for pos, s, e in viz_data['cones']:
        w = Wedge(pos, 60.0, np.degrees(s), np.degrees(e), color='#e63946', alpha=0.2, zorder=2)
        ax.add_patch(w)
        dynamic_patches.append(w)
        
    for pos, nom_g, safe_g in viz_data['lines']:
        l1, = ax.plot([pos[0], nom_g[0]], [pos[1], nom_g[1]], color='#e9c46a', linestyle='--', alpha=0.6, zorder=3)
        l2, = ax.plot([pos[0], safe_g[0]], [pos[1], safe_g[1]], color='#2a9d8f', linestyle='-', linewidth=2, alpha=0.8, zorder=3)
        dynamic_patches.extend([l1, l2])

    scat.set_offsets([a.pos for a in agents])
    if active_goals: goals_scat.set_offsets(active_goals)
    else: goals_scat.set_offsets(np.empty((0, 2)))
        
    return [scat, goals_scat] + dynamic_patches

ani = animation.FuncAnimation(fig, animate, frames=600, interval=30, blit=False)
plt.show()