import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

plt.style.use('dark_background')
fig = plt.figure(figsize=(16, 9))
try:
    fig.canvas.manager.full_screen_toggle()
except:
    pass

ax_sim = fig.add_axes([0.25, 0.0, 0.75, 1.0])
ax_sim.set_aspect('equal')
ax_sim.axis('off')

ax_panel = fig.add_axes([0.0, 0.0, 0.25, 1.0], facecolor='#111111')
ax_panel.axis('off')

ax_N = fig.add_axes([0.05, 0.8, 0.12, 0.02])
ax_k = fig.add_axes([0.05, 0.7, 0.12, 0.02])
ax_nl = fig.add_axes([0.05, 0.6, 0.12, 0.02])
ax_eta1 = fig.add_axes([0.05, 0.5, 0.12, 0.02])
ax_rs = fig.add_axes([0.05, 0.4, 0.12, 0.02])

sl_N = Slider(ax_N, 'N (Agents)', 3, 100, valinit=31, valstep=1, color='#e9c46a')
sl_k = Slider(ax_k, 'k (Branch)', 2, 6, valinit=3, valstep=1, color='#e9c46a')
sl_nl = Slider(ax_nl, '$n_l$ (Leaders)', 1, 6, valinit=2, valstep=1, color='#e9c46a')
sl_eta1 = Slider(ax_eta1, '$\eta_1$', 20, 160, valinit=60, color='#e9c46a')
sl_rs = Slider(ax_rs, '$r_{safe}$', 2, 16, valinit=6, color='#e9c46a')

text_info = fig.text(0.05, 0.25, '', color='white', fontsize=14, verticalalignment='top', fontfamily='monospace')

nodeList = []
alpha_current = 0.0

def etaS(s, eta1, alpha):
    """Geometric decay: eta_{s-1} = eta_1 * alpha^{s-2} for s >= 2"""
    return eta1 * (alpha ** (s - 2)) if s >= 2 else 0

def get_alpha(k, eta1, rs):
    """Calculates maximum admissible decay rate alpha* (Remark 2)"""
    term = np.sin(np.pi / k) - (rs / (2 * eta1))
    a = term / (1 + term)
    return max(0.01, min(0.99, a))

def buildTree(val=None):
    global nodeList, alpha_current
    nodeList.clear()
    
    N = int(sl_N.val)
    k = int(sl_k.val)
    nl = int(sl_nl.val)
    eta1 = sl_eta1.val
    rs = sl_rs.val
    
    if nl > N:
        nl = N
        
    alpha_current = get_alpha(k, eta1, rs)
    
    # Calculate Max Tree Radius to prevent cross-tree overlap
    R_max = eta1 / (1 - alpha_current) if alpha_current < 1 else eta1 * 5
    leader_radius = 0 if nl == 1 else (R_max + rs) / np.sin(np.pi / nl)
    
    # 1. Distribute capacity among leader trees
    N_rem = N - nl
    base_count = N_rem // nl
    extra = N_rem % nl
    tree_sizes = [1 + base_count + (1 if i < extra else 0) for i in range(nl)]
    
    # 2. Assign Global Leaders (Layer 1)
    global_id = 0
    for l in range(nl):
        angle = l * (2 * np.pi / nl)
        x = leader_radius * np.cos(angle)
        y = leader_radius * np.sin(angle)
            
        nodeList.append({
            'id': global_id, 'x': x, 'y': y, 'layer': 1,
            'pidx': None, 'theta': angle, 'rank': 0
        })
        global_id += 1
        
    # 3. Strict Interleaved BFS Assignment
    for l in range(nl):
        target_size = tree_sizes[l]
        assigned = 1
        current_layer = [l]
        layer_idx = 2
        
        while assigned < target_size:
            next_layer = []
            
            if layer_idx == 2:
                for p in current_layer:
                    for c in range(k):
                        if assigned < target_size:
                            parent_node = nodeList[p]
                            eta_s = etaS(layer_idx, eta1, alpha_current)
                            phi = parent_node['theta'] + c * (2 * np.pi / k)
                            nx = parent_node['x'] + eta_s * np.cos(phi)
                            ny = parent_node['y'] + eta_s * np.sin(phi)
                            
                            nodeList.append({'id': global_id, 'x': nx, 'y': ny, 'layer': layer_idx, 
                                             'pidx': p, 'theta': phi, 'rank': c})
                            next_layer.append(global_id)
                            global_id += 1
                            assigned += 1
            else:
                for c in range(k):
                    for p in current_layer:
                        if assigned < target_size:
                            parent_node = nodeList[p]
                            eta_s = etaS(layer_idx, eta1, alpha_current)
                            phi = parent_node['theta'] + c * (2 * np.pi / k)
                            nx = parent_node['x'] + eta_s * np.cos(phi)
                            ny = parent_node['y'] + eta_s * np.sin(phi)
                            
                            nodeList.append({'id': global_id, 'x': nx, 'y': ny, 'layer': layer_idx, 
                                             'pidx': p, 'theta': phi, 'rank': c})
                            next_layer.append(global_id)
                            global_id += 1
                            assigned += 1
                            
            current_layer = next_layer
            layer_idx += 1
            
    draw()

colors = ['#ffffff', '#2a9d8f', '#e9c46a', '#457b9d', '#e63946', '#9b5de5', '#f4a261', '#264653']

def draw():
    ax_sim.clear()
    ax_sim.set_aspect('equal')
    ax_sim.axis('off')
    
    N = int(sl_N.val)
    k = int(sl_k.val)
    eta1 = sl_eta1.val
    rs = sl_rs.val
    
    # Render static edges
    for n in nodeList:
        if n['pidx'] is not None:
            p = nodeList[n['pidx']]
            ax_sim.plot([p['x'], n['x']], [p['y'], n['y']], color='#555555', linestyle='-', zorder=1)
            
    # Group siblings into families for Star visualizations
    families = {}
    for i, n in enumerate(nodeList):
        if n['pidx'] is not None:
            if n['pidx'] not in families:
                families[n['pidx']] = []
            families[n['pidx']].append(i)
            
    # Draw Orbits (eta circles) and Sibling Polygons
    for pidx, child_idxs in families.items():
        p = nodeList[pidx]
        c1 = nodeList[child_idxs[0]]
        eta_s = np.hypot(c1['x'] - p['x'], c1['y'] - p['y'])
        
        # Dashed Orbit Circle
        circ = plt.Circle((p['x'], p['y']), eta_s, color='#888888', fill=False, linestyle='--', alpha=0.5, zorder=2)
        ax_sim.add_patch(circ)
        
        # Filled Sibling Polygon
        if len(child_idxs) >= 2:
            pts = np.array([[nodeList[ci]['x'], nodeList[ci]['y']] for ci in child_idxs])
            layer = nodeList[child_idxs[0]]['layer']
            c = colors[layer % len(colors)]
            poly = plt.Polygon(pts, closed=True, facecolor=c, alpha=0.15, edgecolor=c, zorder=3)
            ax_sim.add_patch(poly)

    # Render nodes, IDs, and Lambda constraints
    shown_lambda = set()
    max_layer = 1
    
    for n in nodeList:
        s = n['layer']
        if s > max_layer: max_layer = s
        
        c = colors[s % len(colors)]
        ax_sim.plot(n['x'], n['y'], 'o', color=c, markersize=14, markeredgecolor='black', zorder=5)
        ax_sim.text(n['x'], n['y'], str(n['id'] + 1), color='black', fontsize=8, fontweight='bold', 
                    ha='center', va='center', zorder=6)
        
        # Rigidity Acquisition Threshold (Applies strictly to Layer 3 and beyond per Lemma 2)
        if s >= 3 and s not in shown_lambda:
            eta_s_minus_2 = etaS(s - 1, eta1, alpha_current) # Extract parent orbit radius
            lam_s = eta_s_minus_2 * (2 * np.sin(np.pi / k) + alpha_current) # Lemma 2 exact bound
            circ = plt.Circle((n['x'], n['y']), lam_s, color='#e63946', fill=False, linestyle=':', alpha=0.6, linewidth=1.5, zorder=4)
            ax_sim.add_patch(circ)
            ax_sim.text(n['x'], n['y'] - lam_s - 5, f"$\\lambda_{{{s}}} \geq {lam_s:.1f}$", color='#e63946', fontsize=12, fontweight='bold', ha='center', va='top', zorder=6)
            shown_lambda.add(s)
            
    # Budget Calculations based on paper bounds
    budget = eta1 * np.sin(np.pi / k) - rs / 2
    cumSum = sum([etaS(s, eta1, alpha_current) for s in range(3, max_layer + 1)])
    
    text_info.set_text(f"LDAG Topology Parameters:\n"
                       f"-------------------------\n"
                       f"Total Agents (N) = {N}\n"
                       f"Leaders (n_l)    = {int(sl_nl.val)}\n"
                       f"Branching (k)    = {k}\n\n"
                       f"$\\alpha^*$       = {alpha_current:.4f}\n"
                       f"Global Budget = {budget:.1f}\n"
                       f"cumSum(L3+)   = {cumSum:.1f}\n"
                       f"Safe Status   = {'VALID' if cumSum <= budget else 'VIOLATED'}")
    
    # Auto-scale
    if len(nodeList) > 0:
        xs = [n['x'] for n in nodeList]
        ys = [n['y'] for n in nodeList]
        margin = max(eta1, 40)
        ax_sim.set_xlim(min(xs) - margin, max(xs) + margin)
        ax_sim.set_ylim(min(ys) - margin, max(ys) + margin)
        
    fig.canvas.draw_idle()

for s in [sl_N, sl_k, sl_nl, sl_eta1, sl_rs]:
    s.on_changed(buildTree)

buildTree()
plt.show()