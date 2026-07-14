import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cvxpy as cp

# ================= PARAMETERS =================
N = 22; k = 3; dim = 2; dt = 0.01; T = 100; steps = int(T / dt)
alpha = 4.0; beta = 6.0
R0 = 6.0; eta = 0.5

# C3BF params
r_cbf = 1.0
gamma_cbf = 2.0
u_max = 50.0
EPS = 1e-8

# --- NEW: VISUALIZATION PARAMETER ---
CONE_AGENT_IDX = 13  # Change this to select which agent's cones to visualize

# ================= HIERARCHY & LOCAL OFFSETS =================
parent = np.zeros(N, dtype=int); depth = np.zeros(N, dtype=int)
local_offset = np.zeros((dim, N)); child_count = np.zeros(N, dtype=int)

next_node = 1; layers = [[0]]
while next_node < N:
    prev_layer = layers[-1]; current_layer = []
    for p in prev_layer:
        for c in range(k):
            if next_node < N:
                parent[next_node] = p
                d = depth[p] + 1; depth[next_node] = d; child_count[p] += 1
                R_level = R0 * (eta ** (d - 1))
                angle = (child_count[p] - 1) * (2 * np.pi / k)
                local_offset[:, next_node] = [R_level * np.cos(angle), R_level * np.sin(angle)]
                current_layer.append(next_node); next_node += 1
    layers.append(current_layer)
max_d = int(np.max(depth))
cmap = cm.get_cmap('jet', max_d + 1)

# ================= GRID INIT =================
x = np.zeros((dim, N))
v = np.zeros((dim, N))
grid_dim = int(np.ceil(np.sqrt(N)))
for i in range(N):
    x[0, i] = (i % grid_dim) * 3.0 - (grid_dim * 1.5)
    x[1, i] = (i // grid_dim) * 3.0 - (grid_dim * 1.5)

# ================= C3BF-QP FILTER =================
def c3bf_filter(u_ref, xi, vi, x_all, v_all, idx):
    G_list = []
    H_list = []
    for j in range(N):
        if j == idx: continue
        p = x_all[:, j] - xi
        pn = np.linalg.norm(p)
        if pn > r_cbf * 1.8: continue
        if pn <= r_cbf * 1.05:
            push = -(p / (pn + 1e-8)) * u_max
            return push
        vr = v_all[:, j] - vi
        vn = np.linalg.norm(vr)
        if vn < 1e-6: continue
        sq = np.sqrt(pn**2 - r_cbf**2)
        h = p @ vr + vn * sq
        G_list.append(p + vr * (sq / vn))
        H_list.append(vn**2 + vn * (p @ vr) / sq + gamma_cbf * h)
    if not G_list:
        return u_ref
    G = np.vstack(G_list); H = np.array(H_list)
    u_var = cp.Variable(dim)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(u_var - u_ref)), [G @ u_var <= H])
    try:
        prob.solve(solver=cp.SCS, verbose=False)
        if u_var.value is not None:
            return u_var.value
        else:
            return u_ref
    except:
        return u_ref

# ================= SIMULATION =================
plt.ion()
fig, ax = plt.subplots(figsize=(10, 8.5))
fig.patch.set_facecolor('white')

for t in range(1, steps + 1):
    u = np.zeros((dim, N))
    for i in range(1, N):
        p = parent[i]
        pos_err = (x[:, p] - x[:, i]) + local_offset[:, i]
        vel_err = v[:, p] - v[:, i]
        
        # Note: According to the provided paper on scalable consensus, 
        # using absolute velocity (- beta * v[:, i]) instead of relative velocity 
        # improves scalability when feedback loops (reverse edges) are present.
        u[:, i] = alpha * pos_err + beta * vel_err

    u_safe = np.zeros((dim, N))
    for i in range(1, N):  # skip agent 0 (static leader)
        u_safe[:, i] = c3bf_filter(u[:, i], x[:, i], v[:, i], x, v, i)

    v[:, 1:] = v[:, 1:] + dt * u_safe[:, 1:]  # only update non-leader
    x[:, 1:] = x[:, 1:] + dt * v[:, 1:]

    if t % 5 == 0:
        ax.clear()
        ax.set_facecolor((0.98, 0.98, 0.98)); ax.grid(True)
        
        # Draw Hierarchy Edges
        for i in range(1, N):
            p = parent[i]
            ax.plot([x[0, p], x[0, i]], [x[1, p], x[1, i]], color=[0.6]*3, lw=1.2)
            dir_vec = (x[:, i] - x[:, p])
            dir_vec = dir_vec / (np.linalg.norm(dir_vec) + 1e-6) * 0.4
            ax.quiver(x[0, p], x[1, p], dir_vec[0], dir_vec[1],
                      angles='xy', scale_units='xy', scale=1,
                      color=[0.4]*3, width=0.005, headwidth=5)
                      
        # --- NEW: COLLISION CONE VISUALIZATION ---
        ego_x = x[:, CONE_AGENT_IDX]
        for j in range(N):
            if j == CONE_AGENT_IDX: continue
            
            p_rel = x[:, j] - ego_x
            dist = np.linalg.norm(p_rel)
            
            # Only draw the cone if the obstacle is within the sensing horizon
            if dist <= r_cbf * 3.0 and dist > r_cbf:
                # 1. Base angle to the obstacle
                ang = np.arctan2(p_rel[1], p_rel[0])
                
                # 2. Cone half-angle (phi)
                phi = np.arcsin(r_cbf / dist)
                
                # 3. Tangent length (Pythagorean theorem)
                L = np.sqrt(dist**2 - r_cbf**2)
                
                # 4. Calculate coordinates of the two tangent touch-points
                t1 = ego_x + L * np.array([np.cos(ang + phi), np.sin(ang + phi)])
                t2 = ego_x + L * np.array([np.cos(ang - phi), np.sin(ang - phi)])
                
                # 5. Draw the shaded physical cone
                cone_poly = plt.Polygon([ego_x, t1, t2], color='red', alpha=0.15, zorder=2)
                ax.add_patch(cone_poly)
                
                # 6. Draw the safety radius border around the obstacle
                obs_circle = plt.Circle((x[0, j], x[1, j]), r_cbf, color='red', fill=False, linestyle='--', alpha=0.5, zorder=2)
                ax.add_patch(obs_circle)
        # -----------------------------------------
        
        # Draw Nodes
        for d_idx in range(max_d + 1):
            idx = np.where(depth == d_idx)[0]
            node_size = 150 * (eta ** d_idx) + 40
            
            # Highlight the CONE_AGENT_IDX with a distinct edge color
            edge_colors = ['cyan' if i == CONE_AGENT_IDX else 'k' for i in idx]
            edge_widths = [2.5 if i == CONE_AGENT_IDX else 1.5 for i in idx]
            
            ax.scatter(x[0, idx], x[1, idx], s=node_size,
                       color=cmap(d_idx), edgecolors=edge_colors, lw=edge_widths, zorder=5)
                       
        ax.set_aspect('equal'); ax.set_xlim([-15, 15]); ax.set_ylim([-15, 15])
        ax.set_title(f'Fractal Splay + C3BF-QP | Visualizing Cone for Agent {CONE_AGENT_IDX} | t={t*dt:.1f}s', fontsize=14)
        plt.draw(); plt.pause(0.01)

plt.ioff(); plt.show()