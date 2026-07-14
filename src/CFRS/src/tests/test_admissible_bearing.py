import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

# --- 1. Core Mathematical Definitions ---
def etaS(s, eta1, alpha):
    return eta1 * (alpha ** (s - 1))

def get_alpha(M, eta1, rs):
    term = np.sin(np.pi / M) - (rs / (2 * eta1))
    a = term / (1 + term)
    return max(0.01, min(0.99, a))

def get_lambda(M, eta_prev, alpha):
    return eta_prev * (2 * np.sin(np.pi / M) + alpha)

# --- 2. GUI & Matplotlib Setup ---
plt.style.use('dark_background')
fig = plt.figure(figsize=(16, 9))

ax_sim = fig.add_axes([0.25, 0.0, 0.75, 1.0])
ax_sim.set_aspect('equal')
ax_sim.axis('off')

ax_panel = fig.add_axes([0.0, 0.0, 0.25, 1.0], facecolor='#111111')
ax_panel.axis('off')

# Sliders & Buttons
ax_nL = fig.add_axes([0.05, 0.8, 0.12, 0.02])
ax_M = fig.add_axes([0.05, 0.7, 0.12, 0.02])
ax_eta1 = fig.add_axes([0.05, 0.6, 0.12, 0.02])
ax_rs = fig.add_axes([0.05, 0.5, 0.12, 0.02])
ax_btn_rand = fig.add_axes([0.05, 0.4, 0.12, 0.04])
ax_btn_exp = fig.add_axes([0.05, 0.35, 0.12, 0.04])

sl_nL = Slider(ax_nL, 'Layers', 2, 5, valinit=3, valstep=1, color='#e9c46a')
sl_M = Slider(ax_M, 'M', 2, 6, valinit=2, valstep=1, color='#e9c46a')
sl_eta1 = Slider(ax_eta1, 'eta1', 40, 160, valinit=120, color='#e9c46a')
sl_rs = Slider(ax_rs, 'r_safe', 2, 16, valinit=6, color='#e9c46a')

btn_rand = Button(ax_btn_rand, 'Randomize Positions', color='#2a9d8f', hovercolor='#457b9d')
btn_exp = Button(ax_btn_exp, 'Export Bearings', color='#e63946', hovercolor='#ff4d4d')

text_info = fig.text(0.05, 0.25, '', color='white', fontsize=12, verticalalignment='top', fontfamily='monospace')
text_state = fig.text(0.3, 0.95, 'STATE: IDLE - Click a Follower (Layer 2+)', color='#e9c46a', fontsize=14, fontweight='bold')

# --- 3. Data Structures ---
nodeList = []
families = []
alpha_current = 0.0

# Export IDs: Layer 1 = Leaders (-1, -2...), Layer 2+ = Followers (0, 1, 2...)
# Dictionary mapping node_index -> export_id
export_ids = {}

# Custom Targets: follower_idx -> {'p1': idx, 'p2': idx, 'target': [x, y]}
custom_targets = {}

# State Machine Variables
state = 0 # 0: Idle, 1: Wait for P1, 2: Wait for P2, 3: Wait for Target
sel_follower = None
sel_p1 = None
sel_p2 = None
current_lambda = 0.0

def buildTree(val=None):
    global families, nodeList, alpha_current, export_ids, custom_targets, state
    families.clear()
    nodeList.clear()
    export_ids.clear()
    custom_targets.clear()
    
    # Reset State
    state = 0
    update_state_text()
    
    nL = int(sl_nL.val)
    M = int(sl_M.val)
    eta1 = sl_eta1.val
    rs = sl_rs.val
    
    alpha_current = get_alpha(M, eta1, rs)
    
    # Root Node (Virtual Leader - ignored in export)
    nodeList.append({'x': 0.0, 'y': 0.0, 'layer': 0, 'pidx': None})
    prevLayerIdxs = [0]
    
    leader_count = 1
    follower_count = 0
    
    for s in range(1, nL):
        eta = etaS(s, eta1, alpha_current)
        if eta < 1.0: break
        
        thisLayerIdxs = []
        for parIdx in prevLayerIdxs:
            baseAngle = np.random.rand() * 2 * np.pi
            childIdxs = []
            
            for c in range(M):
                angle = baseAngle + c * (2 * np.pi / M)
                par = nodeList[parIdx]
                nx = par['x'] + eta * np.cos(angle)
                ny = par['y'] + eta * np.sin(angle)
                
                idx = len(nodeList)
                nodeList.append({'x': nx, 'y': ny, 'layer': s, 'pidx': parIdx})
                childIdxs.append(idx)
                thisLayerIdxs.append(idx)
                
                # Assign Export IDs
                if s == 1:
                    export_ids[idx] = -leader_count
                    leader_count += 1
                else:
                    export_ids[idx] = follower_count
                    follower_count += 1
                
            families.append({'parentIdx': parIdx, 'layer': s, 'childIdxs': childIdxs})
        prevLayerIdxs = thisLayerIdxs

# --- 4. Interaction Logic ---
def update_state_text():
    if state == 0:
        text_state.set_text('STATE: IDLE - Click a Follower (Layer 2+)')
        text_state.set_color('#e9c46a')
    elif state == 1:
        text_state.set_text(f'STATE: Select Parent 1 (Must be Layer {nodeList[sel_follower]["layer"]-1})')
        text_state.set_color('#2a9d8f')
    elif state == 2:
        text_state.set_text(f'STATE: Select Parent 2 (Must be Layer {nodeList[sel_follower]["layer"]-1})')
        text_state.set_color('#2a9d8f')
    elif state == 3:
        text_state.set_text('STATE: Click inside the glowing Lens to set Target Bearing')
        text_state.set_color('#e63946')
    fig.canvas.draw_idle()

def get_closest_node(x, y, max_dist=15.0):
    min_d = float('inf')
    best_idx = None
    for i, n in enumerate(nodeList):
        if n['layer'] == 0: continue # Ignore virtual center
        d = np.hypot(n['x'] - x, n['y'] - y)
        if d < min_d and d < max_dist:
            min_d = d
            best_idx = i
    return best_idx

def on_click(event):
    global state, sel_follower, sel_p1, sel_p2, current_lambda
    if event.inaxes != ax_sim: return
    
    x, y = event.xdata, event.ydata
    
    if state == 0:
        idx = get_closest_node(x, y)
        if idx is not None and nodeList[idx]['layer'] >= 2:
            sel_follower = idx
            state = 1
            
    elif state == 1:
        idx = get_closest_node(x, y)
        req_layer = nodeList[sel_follower]['layer'] - 1
        if idx is not None and nodeList[idx]['layer'] == req_layer:
            sel_p1 = idx
            state = 2
            
    elif state == 2:
        idx = get_closest_node(x, y)
        req_layer = nodeList[sel_follower]['layer'] - 1
        if idx is not None and nodeList[idx]['layer'] == req_layer and idx != sel_p1:
            sel_p2 = idx
            
            # Calculate lambda for the child's layer
            eta_prev = etaS(req_layer, sl_eta1.val, alpha_current)
            current_lambda = get_lambda(int(sl_M.val), eta_prev, alpha_current)
            state = 3
            
    elif state == 3:
        # Check if click is inside the lens of p1 and p2
        p1_pos = np.array([nodeList[sel_p1]['x'], nodeList[sel_p1]['y']])
        p2_pos = np.array([nodeList[sel_p2]['x'], nodeList[sel_p2]['y']])
        target = np.array([x, y])
        
        d1 = np.linalg.norm(target - p1_pos)
        d2 = np.linalg.norm(target - p2_pos)
        
        if d1 <= current_lambda and d2 <= current_lambda:
            custom_targets[sel_follower] = {
                'p1': sel_p1,
                'p2': sel_p2,
                'target': target
            }
            state = 0 # Reset
        else:
            print("Click was outside the Lens! Try again.")

    update_state_text()
    draw()

# --- 5. Export Logic ---
# --- 5. Export Logic ---
def export_bearings(event):
    M_grouped = []
    FORMATIONS = []
    
    print("\n" + "="*60)
    print(" EXPORTED DATA FOR PYTHON SIMULATION ")
    print("="*60)
    
    if not custom_targets:
        print("No bearings configured. Please use the UI to select parents and targets first.")
        return

    # --- 1. Export Positions ---
    # Leaders have negative IDs (-1, -2...), Followers have positive (0, 1, 2...)
    # We sort leaders descending so -1 is first, -2 is second, etc.
    leader_nodes = sorted([idx for idx, eid in export_ids.items() if eid < 0], key=lambda x: -export_ids[x])
    follower_nodes = sorted([idx for idx, eid in export_ids.items() if eid >= 0], key=lambda x: export_ids[x])
    
    print("INIT_LEADERS = np.array([")
    for idx in leader_nodes:
        n = nodeList[idx]
        print(f"    [{n['x']:8.3f}, {n['y']:8.3f}],  # Leader {export_ids[idx]}")
    print("])\n")
    
    print("INIT_FOLLOWERS_POS = np.array([")
    for idx in follower_nodes:
        n = nodeList[idx]
        print(f"    [{n['x']:8.3f}, {n['y']:8.3f}],  # Follower {export_ids[idx]}")
    print("])\n")

    # --- 2. Export Bearings ---
    sorted_followers = sorted(custom_targets.keys(), key=lambda x: export_ids[x])
    
    for f_idx in sorted_followers:
        data = custom_targets[f_idx]
        p1_idx = data['p1']
        p2_idx = data['p2']
        t_pos = data['target']
        
        pos_1 = np.array([nodeList[p1_idx]['x'], nodeList[p1_idx]['y']])
        pos_2 = np.array([nodeList[p2_idx]['x'], nodeList[p2_idx]['y']])
        
        # Vectors: Target -> Parent
        v1 = pos_1 - t_pos
        v2 = pos_2 - t_pos
        
        # Slopes (gy / gx)
        m1 = float(v1[1] / (v1[0] + 1e-12))
        m2 = float(v2[1] / (v2[0] + 1e-12))
        
        M_grouped.extend([m1, m2])
        FORMATIONS.append((export_ids[p1_idx], export_ids[p2_idx], export_ids[f_idx]))

    print(f"M_grouped = [\n    {', '.join([f'{m:.4f}' for m in M_grouped])}\n]")
    print("FORMATIONS = [")
    for form in FORMATIONS:
        print(f"    {form},")
    print("]")
    print("="*60 + "\n")


# --- 6. Drawing Logic ---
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
    ax.add_patch(plt.Polygon(poly_pts, facecolor=color, edgecolor='none', alpha=0.4, zorder=2))

colors = ['#ffffff', '#2a9d8f', '#e9c46a', '#457b9d', '#e63946']

def draw(val=None):
    ax_sim.clear()
    ax_sim.set_aspect('equal')
    ax_sim.axis('off')
    
    # 1. Draw Orbits
    for fam in families:
        par = nodeList[fam['parentIdx']]
        eta = np.linalg.norm(np.array([nodeList[fam['childIdxs'][0]]['x'] - par['x'], 
                                       nodeList[fam['childIdxs'][0]]['y'] - par['y']]))
        circle = plt.Circle((par['x'], par['y']), eta, color='#444444', fill=False, linestyle='--', alpha=0.5, zorder=1)
        ax_sim.add_patch(circle)

    # 2. Draw Interaction States
    if state == 3:
        p1 = np.array([nodeList[sel_p1]['x'], nodeList[sel_p1]['y']])
        p2 = np.array([nodeList[sel_p2]['x'], nodeList[sel_p2]['y']])
        ax_sim.add_patch(plt.Circle((p1[0], p1[1]), current_lambda, color='#e63946', fill=False, linestyle=':', alpha=0.5, zorder=1))
        ax_sim.add_patch(plt.Circle((p2[0], p2[1]), current_lambda, color='#e63946', fill=False, linestyle=':', alpha=0.5, zorder=1))
        draw_lens(ax_sim, p1, p2, current_lambda, '#f9e5b5')

    # 3. Draw Saved Custom Targets
    for f_idx, data in custom_targets.items():
        t_pos = data['target']
        p1_pos = np.array([nodeList[data['p1']]['x'], nodeList[data['p1']]['y']])
        p2_pos = np.array([nodeList[data['p2']]['x'], nodeList[data['p2']]['y']])
        
        # Draw Target Star
        ax_sim.plot(t_pos[0], t_pos[1], '*', color='#9b5de5', markersize=12, zorder=6)
        # Draw Bearing Lines
        ax_sim.plot([t_pos[0], p1_pos[0]], [t_pos[1], p1_pos[1]], color='#9b5de5', linestyle='-', linewidth=1.5, alpha=0.8, zorder=2)
        ax_sim.plot([t_pos[0], p2_pos[0]], [t_pos[1], p2_pos[1]], color='#9b5de5', linestyle='-', linewidth=1.5, alpha=0.8, zorder=2)

    # 4. Draw Nodes
    for i, n in enumerate(nodeList):
        s = n['layer']
        c = '#ffffff' if s == 0 else colors[s % len(colors)]
        s_size = 10 if s == 0 else 6
        
        # Highlight selections
        if i == sel_follower: c = '#f9e5b5' # Yellow
        elif i == sel_p1 or i == sel_p2: c = '#00f5d4' # Cyan
            
        ax_sim.plot(n['x'], n['y'], 'o', color=c, markersize=s_size, markeredgecolor='black', zorder=5)
        
        # Add Export ID Labels
        if i in export_ids:
            ax_sim.text(n['x']+3, n['y']+3, str(export_ids[i]), color='white', fontsize=9, zorder=7)

    # Info Text
    info_str = "Agent ID Map:\n"
    info_str += "L1 (Leaders): Negative IDs\n"
    info_str += "L2+ (Followers): Positive IDs\n\n"
    info_str += "Configured Followers:\n"
    for f_idx in custom_targets.keys():
        info_str += f"- F_{export_ids[f_idx]}\n"
    
    text_info.set_text(info_str)
    
    ax_sim.set_xlim(-260, 260)
    ax_sim.set_ylim(-260, 260)
    fig.canvas.draw_idle()

# --- 6. Event Binding ---
sl_nL.on_changed(lambda val: (buildTree(), draw()))
sl_M.on_changed(lambda val: (buildTree(), draw()))
sl_eta1.on_changed(lambda val: (buildTree(), draw()))
sl_rs.on_changed(lambda val: (buildTree(), draw()))
btn_rand.on_clicked(lambda event: (buildTree(), draw()))
btn_exp.on_clicked(export_bearings)
fig.canvas.mpl_connect('button_press_event', on_click)

# Initialize
buildTree()
draw()
plt.show()