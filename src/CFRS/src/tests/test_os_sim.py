import numpy as np
import time
import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

def evaluate_topology(M_tuple, N_1, r_a, delta_margin):
    """Evaluates a specific layer topology and computes its exact geometric requirements."""
    kappa = len(M_tuple)
    
    # 1. Capacity
    N_s_list = [N_1]
    for M in M_tuple:
        N_s_list.append(N_s_list[-1] * M)
    N_total = sum(N_s_list)
    
    # 2. Kappa = 1
    if kappa == 1:
        M_2 = M_tuple[0]
        eta2 = max(r_a + delta_margin, (r_a / (2 * np.sin(np.pi / M_2))) + delta_margin)
        d_L = 2 * eta2 + r_a + delta_margin
        lambda_req = d_L + eta2
            
        return {
            'lambda': lambda_req, 'N': N_total, 'kappa': kappa, 'N_1': N_1,
            'M_tuple': M_tuple, 'eta2': eta2, 'alpha': 0.0,
            'eta_list': [eta2], 'N_list': N_s_list, 'd_L': d_L, 'feasible': True
        }
        
    # 3. Kappa >= 2 (Bisection for exact alpha)
    alpha_lo = 0.001
    alpha_hi = 0.999
    best_alpha = -1.0
    best_eta_list = []
    
    for _ in range(50):
        alpha = (alpha_lo + alpha_hi) / 2.0
        eta2 = (r_a + delta_margin) / (alpha ** (kappa - 1))
        eta_s_list = [eta2 * (alpha ** i) for i in range(kappa)]
        
        feasible = True
        
        # Intra-family check
        for idx in range(kappa):
            if eta_s_list[idx] < (r_a / (2 * np.sin(np.pi / M_tuple[idx]))) + delta_margin:
                feasible = False
                break
                
        if not feasible:
            alpha_hi = alpha
            continue
            
        # Inter-family check
        for idx in range(1, kappa):
            rhs = np.sin(np.pi / M_tuple[idx - 1]) - ((r_a + delta_margin) / (2 * eta_s_list[idx - 1]))
            if rhs <= 0 or (alpha / (1.0 - alpha)) > rhs:
                feasible = False
                break
                
        if feasible:
            best_alpha = alpha
            best_eta_list = eta_s_list
            alpha_lo = alpha
        else:
            alpha_hi = alpha
            
    if best_alpha < 0:
        return {'feasible': False, 'N': N_total, 'M_tuple': M_tuple, 'N_1': N_1}
        
    # 4. Compute Lambda
    max_subtree_radius = sum(best_eta_list)
    d_L = 2 * max_subtree_radius + r_a + delta_margin
    lambda_req = d_L + best_eta_list[0]
        
    for idx in range(1, kappa):
        lam_s = best_eta_list[idx - 1] * (2 * np.sin(np.pi / M_tuple[idx - 1]) + best_alpha)
        if lam_s > lambda_req:
            lambda_req = lam_s
            
    return {
        'lambda': lambda_req, 'N': N_total, 'kappa': kappa, 'N_1': N_1,
        'M_tuple': M_tuple, 'eta2': best_eta_list[0], 'alpha': best_alpha,
        'eta_list': best_eta_list, 'N_list': N_s_list, 'd_L': d_L, 'feasible': True
    }

class SwarmOptimizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Swarm Topology B&B Optimizer")
        self.root.geometry("1400x900")
        self.root.configure(bg="#2b2b2b")
        
        # Parameters
        self.N_desired = 50
        self.r_a = 1.0
        self.delta_margin = 0.1
        
        self.best_lambda = float('inf')
        self.best_config = None
        self.nodes_evaluated = 0
        self.is_playing = False
        self.generator = None
        self.delay_ms = 100
        
        self.setup_ui()
        self.reset_search()

    def setup_ui(self):
        # Left Control Panel
        control_frame = tk.Frame(self.root, width=350, bg="#333333", padx=20, pady=20)
        control_frame.pack(side=tk.LEFT, fill=tk.Y)
        
        lbl_style = {"bg": "#333333", "fg": "white", "font": ("Arial", 12)}
        title_style = {"bg": "#333333", "fg": "#e9c46a", "font": ("Arial", 14, "bold")}
        
        tk.Label(control_frame, text="Optimization Controls", **title_style).pack(pady=(0, 20))
        
        # Speed Slider
        tk.Label(control_frame, text="Simulation Speed:", **lbl_style).pack(anchor="w")
        self.speed_slider = ttk.Scale(control_frame, from_=1000, to=1, orient=tk.HORIZONTAL, command=self.update_speed)
        self.speed_slider.set(self.delay_ms)
        self.speed_slider.pack(fill=tk.X, pady=(0, 20))
        
        # Buttons
        btn_frame = tk.Frame(control_frame, bg="#333333")
        btn_frame.pack(fill=tk.X, pady=(0, 20))
        
        self.btn_play = tk.Button(btn_frame, text="Play", command=self.toggle_play, bg="#2a9d8f", fg="white", width=8)
        self.btn_play.pack(side=tk.LEFT, padx=5)
        
        self.btn_step = tk.Button(btn_frame, text="Step", command=self.step_once, bg="#457b9d", fg="white", width=8)
        self.btn_step.pack(side=tk.LEFT, padx=5)
        
        self.btn_reset = tk.Button(btn_frame, text="Reset", command=self.reset_search, bg="#e63946", fg="white", width=8)
        self.btn_reset.pack(side=tk.LEFT, padx=5)
        
        # Status Readout
        tk.Label(control_frame, text="Current Evaluation", **title_style).pack(anchor="w", pady=(20, 10))
        
        self.lbl_status = tk.Label(control_frame, text="Status: Waiting", fg="#f4a261", bg="#333333", font=("Arial", 12, "bold"))
        self.lbl_status.pack(anchor="w")
        
        self.lbl_topology = tk.Label(control_frame, text="Topology: N/A", **lbl_style)
        self.lbl_topology.pack(anchor="w")
        
        self.lbl_metrics = tk.Label(control_frame, text="N: 0 | λ: N/A", **lbl_style)
        self.lbl_metrics.pack(anchor="w")
        
        tk.Label(control_frame, text="Global Best Found", **title_style).pack(anchor="w", pady=(30, 10))
        self.lbl_best = tk.Label(control_frame, text="None yet", **lbl_style, justify=tk.LEFT)
        self.lbl_best.pack(anchor="w")
        
        # Right Plot Panel
        plot_frame = tk.Frame(self.root, bg="#1e1e1e")
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        plt.style.use('dark_background')
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.fig.patch.set_facecolor('#1e1e1e')
        self.ax.set_facecolor('#1e1e1e')
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def update_speed(self, val):
        self.delay_ms = int(float(val))

    def reset_search(self):
        self.is_playing = False
        self.btn_play.config(text="Play")
        self.btn_step.config(state=tk.NORMAL)
        
        self.best_lambda = float('inf')
        self.best_config = None
        self.nodes_evaluated = 0
        self.generator = self.branch_and_bound_generator()
        
        self.ax.clear()
        self.ax.axis('off')
        self.ax.set_title("Ready to start optimization", color="white")
        self.canvas.draw()
        
        self.lbl_status.config(text="Status: Ready", fg="#f4a261")
        self.lbl_topology.config(text="Topology: N/A")
        self.lbl_metrics.config(text="N: 0 | λ: N/A")
        self.lbl_best.config(text="None yet")

    def toggle_play(self):
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.btn_play.config(text="Pause")
            self.btn_step.config(state=tk.DISABLED)
            self.run_loop()
        else:
            self.btn_play.config(text="Play")
            self.btn_step.config(state=tk.NORMAL)

    def step_once(self):
        try:
            state = next(self.generator)
            self.process_state(state)
        except StopIteration:
            self.is_playing = False
            self.btn_play.config(state=tk.DISABLED)
            self.btn_step.config(state=tk.DISABLED)
            self.lbl_status.config(text="Status: Optimization Complete", fg="#2a9d8f")

    def run_loop(self):
        if self.is_playing:
            self.step_once()
            if self.is_playing:  # check again in case it finished during step
                self.root.after(self.delay_ms, self.run_loop)

    def process_state(self, state):
        cfg = state['config']
        status = state['status']
        
        # Update UI Text
        m_str = f"N_1={cfg['N_1']} | M={cfg['M_tuple']}"
        self.lbl_topology.config(text=f"Topology: {m_str}")
        
        if cfg.get('feasible'):
            self.lbl_metrics.config(text=f"N: {cfg['N']} | λ: {cfg['lambda']:.2f}m")
        else:
            self.lbl_metrics.config(text=f"N: {cfg['N']} | λ: N/A (Collision)")
            
        if status == 'evaluating':
            self.lbl_status.config(text="Branching Deeper...", fg="#e9c46a")
        elif status == 'pruned_infeasible':
            self.lbl_status.config(text="Pruned: Geometry Collapsed", fg="#e63946")
        elif status == 'pruned_capacity':
            self.lbl_status.config(text="Pruned: Target N Reached", fg="#2a9d8f")
        elif status == 'pruned_lambda':
            self.lbl_status.config(text="Pruned: λ Exceeds Best", fg="#9b5de5")
            
        if self.best_config:
            b = self.best_config
            self.lbl_best.config(text=f"Best λ: {b['lambda']:.2f}m\nCapacity N: {b['N']}\nN_1: {b['N_1']}, M: {b['M_tuple']}")
            
        # Update Plot
        self.ax.clear()
        self.ax.axis('off')
        
        title_color = "#e9c46a" if status == 'evaluating' else "#e63946" if "Pruned" in self.lbl_status.cget("text") else "#2a9d8f"
        self.ax.set_title(f"{m_str} - {self.lbl_status.cget('text')}", color=title_color, pad=20, fontsize=14)
        
        if cfg.get('feasible'):
            self.plot_swarm(cfg)
        else:
            self.ax.text(0, 0, "Geometry Infeasible\n(Agents Overlap)", color="#e63946", ha="center", va="center", fontsize=16)
            self.ax.set_xlim(-10, 10)
            self.ax.set_ylim(-10, 10)
            
        self.canvas.draw()

    def plot_swarm(self, config):
        """Draws the swarm layout forcing circular orbits as requested."""
        colors = ['#ffffff', '#2a9d8f', '#e9c46a', '#457b9d', '#e63946', '#9b5de5']
        nodeList = []
        families = []
        
        N_1 = config['N_1']
        d_L = config.get('d_L', 100) # fallback if something goes wrong
        
        if N_1 == 2:
            R_L = d_L / 2.0
        else:
            R_L = d_L / (2 * np.sin(np.pi / N_1))
            
        prevLayerIdxs = []
        for i in range(N_1):
            angle = i * (2 * np.pi / N_1)
            nodeList.append({'x': R_L * np.cos(angle), 'y': R_L * np.sin(angle), 'layer': 1})
            prevLayerIdxs.append(i)
            
        # Draw base orbit for leaders
        circle = plt.Circle((0, 0), R_L, color='#555555', fill=False, linestyle='-', alpha=0.6)
        self.ax.add_patch(circle)
        
        if config.get('kappa', 0) > 0:
            for i in range(config['kappa']):
                s = i + 2
                M_s = config['M_tuple'][i]
                eta_orbit = config['eta_list'][i]
                
                thisLayerIdxs = []
                for parIdx in prevLayerIdxs:
                    baseAngle = np.random.rand() * 2 * np.pi
                    childIdxs = []
                    for c in range(M_s):
                        childIdxs.append(len(nodeList))
                        thisLayerIdxs.append(len(nodeList))
                        nodeList.append({'x': 0.0, 'y': 0.0, 'layer': s})
                    families.append({'parentIdx': parIdx, 'baseAngle': baseAngle, 'eta': eta_orbit, 'layer': s, 'childIdxs': childIdxs})
                prevLayerIdxs = thisLayerIdxs

        for fam in families:
            par = nodeList[fam['parentIdx']]
            M = len(fam['childIdxs'])
            for c, ci in enumerate(fam['childIdxs']):
                a = fam['baseAngle'] + 2 * np.pi * c / M
                nodeList[ci]['x'] = par['x'] + fam['eta'] * np.cos(a)
                nodeList[ci]['y'] = par['y'] + fam['eta'] * np.sin(a)

            # FORCE CIRCULAR ORBIT VISUALIZATION HERE
            circle = plt.Circle((par['x'], par['y']), fam['eta'], color='#aaaaaa', fill=False, linestyle='--', alpha=0.5)
            self.ax.add_patch(circle)

        # Plot nodes
        for n in nodeList:
            s = n['layer']
            self.ax.plot(n['x'], n['y'], 'o', color=colors[s % len(colors)], markersize=5, markeredgecolor='black', zorder=5)

        # Auto-scale limits based on outermost agents
        if nodeList:
            max_r = max(np.sqrt(n['x']**2 + n['y']**2) for n in nodeList)
            limit = max_r * 1.3
            if limit < 10: limit = 10
            self.ax.set_xlim(-limit, limit)
            self.ax.set_ylim(-limit, limit)

    def branch_and_bound_generator(self):
        def explore(M_tuple, N_1):
            self.nodes_evaluated += 1
            res = evaluate_topology(M_tuple, N_1, self.r_a, self.delta_margin)
            
            yield {'status': 'evaluating', 'config': res}
            
            # Prune 1: Infeasible
            if not res['feasible']:
                yield {'status': 'pruned_infeasible', 'config': res}
                return 
                
            # Prune 2: Target Met
            if res['N'] >= self.N_desired:
                if res['lambda'] < self.best_lambda:
                    self.best_lambda = res['lambda']
                    self.best_config = res
                yield {'status': 'pruned_capacity', 'config': res}
                return 
                
            # Prune 3: Monotonic Oracle
            if res['lambda'] >= self.best_lambda:
                yield {'status': 'pruned_lambda', 'config': res}
                return 
                
            # Prune 4: Overshoot fail-safe
            if res['N'] > self.N_desired * 10:
                return
            
            # Branch
            for M_next in range(2, 11):
                yield from explore(M_tuple + (M_next,), N_1)

        for N_1 in range(2, 7):
            for M_2 in range(2, 11):
                yield from explore((M_2,), N_1)

if __name__ == "__main__":
    root = tk.Tk()
    app = SwarmOptimizerApp(root)
    root.mainloop()