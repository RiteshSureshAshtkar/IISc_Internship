import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
from matplotlib.patches import Polygon, FancyArrowPatch, Circle, Wedge
import matplotlib

matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['font.family'] = 'serif'

N = 20
k = 3
dim = 2
dt = 0.01
T = 20
steps = int(T / dt)

k_p_base = 4.0
k_v_base = 6.0
TS_FACTOR = 4.0   

eta_1 = 8.0         
r_a = 1.5          
term = np.sin(np.pi / k) - r_a / (2 * eta_1)
alpha = term / (1 + term)
print(alpha)

gamma_cbf = 2.0
u_max = 80.0
SENSING_RANGE = 1.8 

parent = np.zeros(N, dtype=int)
depth = np.zeros(N, dtype=int)
local_splay_angle = np.zeros(N)
theta = np.zeros(N)

old_parent = np.zeros(N, dtype=int)
old_depth = np.zeros(N, dtype=int)

# 1. Exact Original BFS Sequence
next_node = 1
for c in range(k):
    if next_node < N:
        old_parent[next_node] = 0
        old_depth[next_node] = 1
        next_node += 1

curr_d = 1
while next_node < N:
    p_at_lev = np.where(old_depth == curr_d)[0]
    gps = np.unique(old_parent[p_at_lev])
    for rank in range(k):
        for gp in gps:
            sibs = [idx for idx in p_at_lev if old_parent[idx] == gp]
            if rank < len(sibs):
                p = sibs[rank]
                for c in range(k):
                    if next_node < N:
                        old_parent[next_node] = p
                        old_depth[next_node] = curr_d + 1
                        next_node += 1
    curr_d += 1

# 2. Re-indexing: Group contiguously by Tree
tree_ids = np.zeros(N, dtype=int)
for i in range(1, N):
    curr = i
    while old_depth[curr] > 1:
        curr = old_parent[curr]
    tree_ids[i] = curr

new_to_old = [0]
# 1. Leaders assigned first: 1, 2, 3...
for l in range(1, k + 1):
    new_to_old.append(l)

# 2. Exhaust trees one by one for followers
for leader_id in range(1, k + 1):
    nodes_in_tree = np.where(tree_ids == leader_id)[0]
    followers = [n for n in nodes_in_tree if n != leader_id]
    new_to_old.extend(followers)

old_to_new = np.zeros(N, dtype=int)
for new_id, old_id in enumerate(new_to_old):
    old_to_new[old_id] = new_id

for old_id in range(1, N):
    new_id = old_to_new[old_id]
    parent[new_id] = old_to_new[old_parent[old_id]]
    depth[new_id] = old_depth[old_id]

for i in range(1, N):
    p = parent[i]
    sibs = np.where(parent == p)[0]
    birth_order = np.where(sibs == i)[0][0]
    local_splay_angle[i] = birth_order * (2 * np.pi / k)
    
    
x = np.zeros((dim, N))
v = np.zeros((dim, N))

for i in range(1, N):
    p = parent[i]
    r = np.random.uniform(1.5, SENSING_RANGE * 0.8) 
    ang = np.random.uniform(0, 2 * np.pi)
    offset = np.array([r * np.cos(ang), r * np.sin(ang)])
    x[:, i] = x[:, p] + offset

# x = np.zeros((dim, N))
# v = np.zeros((dim, N))

# leaders_idx = np.where(depth == 1)[0]
# n_leaders = len(leaders_idx)
# R_leader = 5.0 

# for i in range(1, N):
#     if depth[i] == 1:
#         rank = np.where(leaders_idx == i)[0][0]
#         ang = rank * (2 * np.pi / n_leaders)
#         x[:, i] = [R_leader * np.cos(ang), R_leader * np.sin(ang)]
#     else:
#         p = parent[i]
        
#         eta_s = eta_1 * (alpha ** (depth[i] - 2)) 
#         r = np.random.uniform(eta_s * 0.5, eta_s * 1.1) 
        
#         ang = np.random.uniform(0, 2 * np.pi)
        
#         offset = np.array([r * np.cos(ang), r * np.sin(ang)])
#         x[:, i] = x[:, p] + offset

max_d = int(np.max(depth))

def c3bf_filter(u_ref, xi, vi, x_all, v_all, idx, depth_map):
    G_list = []
    H_list = []
    for j in range(N):
        if j == idx: continue
        if depth_map[j] > depth_map[idx]: continue
        
        p_vec = x_all[:, j] - xi
        pn = np.linalg.norm(p_vec)
        if pn > r_a * 2.8: continue 
        if pn <= r_a * 1.05: return -(p_vec / (pn + 1e-8)) * u_max
        
        vr = v_all[:, j] - vi
        vn = np.linalg.norm(vr)
        if vn < 1e-6: continue
        
        sq = np.sqrt(max(0, pn**2 - r_a**2))
        h = p_vec @ vr + vn * sq
        G_list.append(p_vec + vr * (sq / vn))
        H_list.append(vn**2 + vn * (p_vec @ vr) / sq + gamma_cbf * h)
        
    if not G_list: return u_ref
    u_var = cp.Variable(dim)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(u_var - u_ref)), [np.vstack(G_list) @ u_var <= np.array(H_list)])
    try:
        prob.solve(solver=cp.SCS, verbose=False)
        return u_var.value if u_var.value is not None else u_ref
    except: return u_ref

plt.ion()
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_facecolor('#ffffff')
ax.set_aspect('equal')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_visible(True)
ax.spines['left'].set_visible(True)
ax.tick_params(axis='both', which='both', bottom=True, left=True, labelbottom=True, labelleft=True)

ax.set_xlabel('x-axis', fontsize=24, fontweight='bold')
ax.set_ylabel('y-axis', fontsize=24, fontweight='bold')

edge_patches = []
ring_patches = []

colors_blue = [(0.0, 0.3, 0.7), (0.2, 0.6, 0.9), (0.6, 0.85, 0.95)]
colors_green = [(0.2, 0.5, 0.1), (0.4, 0.8, 0.2), (0.7, 0.95, 0.5)]

scatters_outer = {}
scatters_inner = {}

leaders_idx = np.where(depth == 1)[0]
size_l = 350
leader_scatter = ax.scatter(x[0, leaders_idx], x[1, leaders_idx], s=size_l, c='red', 
                            edgecolors='black', linewidths=1.5, marker='>', zorder=6)

for d in range(2, max_d + 1):
    ids = np.where(depth == d)[0]
    scale_factor = max(0, d - 1) 
    size = 300 * (alpha**scale_factor) + 120
    
    c_edge = []
    for i in ids:
        rank = int(np.round(local_splay_angle[i] / (2 * np.pi / k)))
        if d == 2:
            c_edge.append(colors_blue[rank % 3])
        else:
            c_edge.append(colors_green[rank % 3])
            
    scatters_outer[d] = ax.scatter(x[0, ids], x[1, ids], s=size, facecolors=c_edge, 
                                   edgecolors='black', linewidths=1.5, zorder=4)
    scatters_inner[d] = ax.scatter(x[0, ids], x[1, ids], s=size/4.0, facecolors='white', 
                                   edgecolors='none', zorder=5)

label_objs = []
for i in range(1, N):
    if depth[i] == 1:
        fs = 20
    elif depth[i] == 2:
        fs = 18
    else:
        fs = 16
        
    txt = ax.text(x[0, i], x[1, i] + 0.9, str(i), color='black', ha='center', va='bottom', 
                  fontsize=fs, fontweight='bold', zorder=10)
    label_objs.append((i, txt))

leaf_ids = np.where(depth == 3)[0]
cone_patches = []

time_text = ax.text(0.95, 0.95, '', transform=ax.transAxes, fontsize=24, 
                    fontweight='bold', ha='right', va='top', 
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.5'), zorder=10)

margin = 2.0
x_min, x_max = np.min(x[0, :]), np.max(x[0, :])
y_min, y_max = np.min(x[1, :]), np.max(x[1, :])
ax.set_xlim([x_min - margin, x_max + margin])
ax.set_ylim([y_min - margin, y_max + margin])
fig.canvas.draw()  

for t in range(1, steps + 1):
    u_nom = np.zeros((dim, N))
    
    for i in range(1, N):
        p = parent[i]
        theta[i] = theta[p] + local_splay_angle[i] 
        gain_ratio = TS_FACTOR ** (depth[i] - 1)
        k_p_i = k_p_base * gain_ratio
        k_v_i = k_v_base * gain_ratio
        
        eta_s = eta_1 * (alpha ** (depth[i] - 2)) 
        phi = theta[i]
        d_local = np.array([eta_s * np.cos(phi), eta_s * np.sin(phi)])
        
        u_nom[:, i] = k_p_i * ((x[:, p] + d_local) - x[:, i]) + k_v_i * (v[:, p] - v[:, i])

    u_safe = np.zeros((dim, N))
    for i in range(1, N):
        u_safe[:, i] = c3bf_filter(u_nom[:, i], x[:, i], v[:, i], x, v, i, depth)

    v[:, 1:] += dt * u_safe[:, 1:]
    x[:, 1:] += dt * v[:, 1:]

    if t % 1 == 0:
        for p in edge_patches: p.remove()
        edge_patches.clear()
        for p in ring_patches: p.remove()
        ring_patches.clear()

        for c_i in range(1, N):
            p_i = parent[c_i]
            if p_i == 0: continue
            
            if depth[c_i] == 2:
                col, lw = (0.0, 0.0, 0.0, 1.0), 1.6
                mut = 14
                shrA, shrB = 14, 13
            else:
                col, lw = (0.35, 0.35, 0.35, 0.75), 1.1
                mut = 10
                shrA, shrB = 8, 7
                
            arr = FancyArrowPatch((x[0, p_i], x[1, p_i]), (x[0, c_i], x[1, c_i]), 
                                  arrowstyle="-|>", mutation_scale=mut, 
                                  lw=lw, color=col, shrinkA=shrA, shrinkB=shrB, zorder=2)
            ax.add_patch(arr)
            edge_patches.append(arr)

        if len(leaders_idx) > 1:
            for li in range(len(leaders_idx)):
                l1 = leaders_idx[li]
                l2 = leaders_idx[(li + 1) % len(leaders_idx)]
                arr = FancyArrowPatch((x[0, l1], x[1, l1]), (x[0, l2], x[1, l2]), 
                                      arrowstyle="-|>", mutation_scale=20, lw=2.5, 
                                      color="black", shrinkA=16, shrinkB=16, zorder=3)
                ax.add_patch(arr)
                ring_patches.append(arr)

        leader_scatter.set_offsets(np.column_stack([x[0, leaders_idx], x[1, leaders_idx]]))

        for d in range(2, max_d + 1):
            ids = np.where(depth == d)[0]
            pts = np.column_stack([x[0, ids], x[1, ids]])
            scatters_outer[d].set_offsets(pts)
            scatters_inner[d].set_offsets(pts)

        for i, txt in label_objs:
            txt.set_position((x[0, i], x[1, i] + 0.5))

        for p_patch in cone_patches:
            p_patch.remove()
        cone_patches.clear()
        
        for idx in leaf_ids:
            ego_x = x[:, idx]
            for j in range(1, N):
                if j == idx: continue
                p_rel = x[:, j] - ego_x
                dist = np.linalg.norm(p_rel)
                if r_a < dist <= r_a * 1.5:
                    ang = np.arctan2(p_rel[1], p_rel[0])
                    phi_angle = np.arcsin(r_a / dist)
                    L = np.sqrt(dist**2 - r_a**2)
                    
                    ang_deg, phi_deg = np.degrees(ang), np.degrees(phi_angle)
                    
                    w = Wedge(ego_x, L, ang_deg - phi_deg, ang_deg + phi_deg, 
                              facecolor=(0.9, 0.2, 0.2, 0.1), edgecolor=(0.8, 0.1, 0.1, 0.5), 
                              lw=1.0, zorder=2)
                    ax.add_patch(w)
                    cone_patches.append(w)
                    
                    t1 = ego_x + L * np.array([np.cos(ang + phi_angle), np.sin(ang + phi_angle)])
                    t2 = ego_x + L * np.array([np.cos(ang - phi_angle), np.sin(ang - phi_angle)])
                    l1, = ax.plot([ego_x[0], t1[0]], [ego_x[1], t1[1]], color=(0.8, 0.1, 0.1, 0.6), ls='--', lw=1.0, zorder=3)
                    l2, = ax.plot([ego_x[0], t2[0]], [ego_x[1], t2[1]], color=(0.8, 0.1, 0.1, 0.6), ls='--', lw=1.0, zorder=3)
                    cone_patches.extend([l1, l2])
                    
                    obs_circ = Circle(x[:, j], r_a, facecolor='none', edgecolor=(0.8, 0.1, 0.1, 0.6), 
                                      lw=1.2, ls=':', zorder=3)
                    ax.add_patch(obs_circ)
                    cone_patches.append(obs_circ)

        margin = 2.0
        x_min, x_max = np.min(x[0, :]), np.max(x[0, :])
        y_min, y_max = np.min(x[1, :]), np.max(x[1, :])
        
        x_range = x_max - x_min
        y_range = y_max - y_min
        max_range = max(x_range, y_range)
        
        x_center = (x_max + x_min) / 2
        y_center = (y_max + y_min) / 2
        
        ax.set_xlim([x_center - max_range/2 - margin, x_center + max_range/2 + margin])
        ax.set_ylim([y_center - max_range/2 - margin, y_center + max_range/2 + margin])
        
        time_text.set_text(f"t = {t*dt:.2f} s")

        fig.canvas.draw_idle()
        fig.canvas.flush_events()

plt.ioff()
plt.show()