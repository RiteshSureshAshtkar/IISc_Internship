import numpy as np
import time
import matplotlib.pyplot as plt

def evaluate_topology(M_tuple, N_1, r_a, delta_margin):
    """Evaluates a specific layer topology and computes its exact geometric requirements."""
    kappa = len(M_tuple)
    
    # 1. Capacity
    N_s_list = [N_1]
    for M in M_tuple:
        N_s_list.append(N_s_list[-1] * M)
    N_total = sum(N_s_list)
    
    # 2. Kappa = 1 (Terminal condition met immediately)
    if kappa == 1:
        M_2 = M_tuple[0]
        eta2 = max(r_a + delta_margin, (r_a / (2 * np.sin(np.pi / M_2))) + delta_margin)
        d_L = 2 * eta2 + r_a + delta_margin
        
        # FIXED: Rigidity only requires seeing ONE adjacent leader, worst-case distance is d_L + eta2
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
        return {'feasible': False}
        
    # 4. Compute Lambda
    max_subtree_radius = sum(best_eta_list)
    d_L = 2 * max_subtree_radius + r_a + delta_margin
    
    # FIXED: lambda_req is strictly d_L + eta2, regardless of how many leaders there are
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


def run_swarm_optimizer(N_desired, r_a, delta_margin):
    print(f"--- B&B EXACT SWARM OPTIMIZER ---")
    print(f"Target Agents (N) : {N_desired}")
    print(f"Safety Radius (r_a): {r_a}m")
    print(f"Safety Slack (δ)  : {delta_margin}m\n")
    
    start_time = time.time()
    candidates = []
    
    best_lambda = float('inf')
    best_config = None
    nodes_evaluated = 0

    # N_1 strictly bounds at 6 because hex circumradius explodes thereafter
    for N_1 in range(2, 7):
        
        def branch_and_bound(M_tuple):
            nonlocal best_lambda, best_config, nodes_evaluated
            nodes_evaluated += 1
            
            res = evaluate_topology(M_tuple, N_1, r_a, delta_margin)
            
            # PRUNE 1: Physically impossible geometry
            if not res['feasible']:
                return 
                
            candidates.append(res)
            
            # PRUNE 2: Target capacity met. Extending will strictly inflate lambda.
            if res['N'] >= N_desired:
                if res['lambda'] < best_lambda:
                    best_lambda = res['lambda']
                    best_config = res
                return 
                
            # PRUNE 3: The Monotonic Oracle. If prefix lambda exceeds our best known, discard the infinite subtree.
            if res['lambda'] >= best_lambda:
                return 
                
            # PRUNE 4: Wild capacity overshoot (fail-safe)
            if res['N'] > N_desired * 10:
                return
            
            # Branch into the next layer!
            for M_next in range(2, 11):
                branch_and_bound(M_tuple + (M_next,))

        for M_2 in range(2, 11):
            branch_and_bound((M_2,))

    solve_time = time.time() - start_time
    print(f"Evaluations complete in {solve_time:.4f} seconds.")
    print(f"Total Nodes Evaluated     : {nodes_evaluated}")
    print(f"Valid Configurations Saved: {len(candidates)}\n")

    if not best_config:
        print("ERROR: No feasible configurations found.")
        return
        
    print(f"=== ABSOLUTE OPTIMAL ARCHITECTURE ===")
    print(f"Required Sensing Range (λ) : {best_config['lambda']:.3f} m")
    print(f"Total Agents Accommodated  : {best_config['N']} (Target: {N_desired})")
    print(f"Global Leaders (N_1)       : {best_config['N_1']}")
    print(f"Layers (κ)                 : {best_config['kappa']} follower layers")
    print(f"Branching (M_s)            : {best_config['M_tuple']}")
    print(f"Leader Distance (d_L)      : {best_config['d_L']:.3f} m")
    print(f"Base Orbit (η_2)           : {best_config['eta2']:.3f} m")
    if best_config['kappa'] > 1:
        print(f"Decay Factor (α*)          : {best_config['alpha']:.4f}\n")
    else:
        print(f"Decay Factor (α*)          : N/A\n")
    
    print("Layer Breakdown & Safety Proofs:")
    for i in range(best_config['kappa']):
        s = i + 2
        M_s = best_config['M_tuple'][i]
        eta_s = best_config['eta_list'][i]
        agents_in_layer = best_config['N_list'][i+1]
        
        slack = eta_s - (r_a / (2 * np.sin(np.pi / M_s)))
        print(f"  Layer {s}: M = {M_s:2d} | Agents = {agents_in_layer:4d} | η_{s} = {eta_s:.3f}m | Slack = +{slack:.3f}m")
              
    plot_pareto(candidates, N_desired)
    plot_swarm_structure(best_config, r_a, delta_margin)
    plt.show()

def plot_pareto(candidates, N_desired):
    candidates.sort(key=lambda x: (x['lambda'], -x['N']))
    pareto_front = []
    max_N_so_far = -1
    for c in candidates:
        if c['N'] > max_N_so_far:
            pareto_front.append(c)
            max_N_so_far = c['N']

    lambdas = [c['lambda'] for c in pareto_front]
    Ns = [c['N'] for c in pareto_front]
    
    fig = plt.figure(figsize=(10, 6))
    plt.style.use('dark_background')
    
    plt.step(Ns, lambdas, where='post', color='#2a9d8f', alpha=0.5)
    plt.plot(Ns, lambdas, 'o', color='#e9c46a', markersize=6)
    plt.plot(Ns[0], lambdas[0], '*', color='#e63946', markersize=15, label=f'Optimal (λ={lambdas[0]:.2f}, N={Ns[0]})')
    plt.axvline(x=N_desired, color='#e63946', linestyle='--', alpha=0.5, label=f'Constraint: N >= {N_desired}')
    
    plt.title("B&B Multi-Objective Pareto Front", color='white', fontsize=14)
    plt.xlabel("Total Agents Accommodated (N)", color='white')
    plt.ylabel("Required Sensing Range $\lambda$ (meters)", color='white')
    plt.grid(True, alpha=0.2)
    plt.legend()
    plt.tight_layout()

def plot_swarm_structure(best, r_a, delta_margin):
    fig, ax = plt.subplots(figsize=(12, 12))
    plt.style.use('dark_background')
    ax.set_aspect('equal')
    
    colors = ['#ffffff', '#2a9d8f', '#e9c46a', '#457b9d', '#e63946', '#9b5de5']
    nodeList = []
    families = []
    
    N_1 = best['N_1']
    if N_1 == 2:
        R_L = best['d_L'] / 2.0
    else:
        R_L = best['d_L'] / (2 * np.sin(np.pi / N_1))
        
    prevLayerIdxs = []
    for i in range(N_1):
        angle = i * (2 * np.pi / N_1)
        nodeList.append({'x': R_L * np.cos(angle), 'y': R_L * np.sin(angle), 'layer': 1})
        prevLayerIdxs.append(i)
    
    for i in range(best['kappa']):
        s = i + 2
        M_s = best['M_tuple'][i]
        eta_orbit = best['eta_list'][i]
        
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

    for fam in families:
        par = nodeList[fam['parentIdx']]
        circle = plt.Circle((par['x'], par['y']), fam['eta'], color='#555555', fill=False, linestyle='--', alpha=0.4)
        ax.add_patch(circle)
        if len(fam['childIdxs']) >= 2:
            pts = np.array([[nodeList[ci]['x'], nodeList[ci]['y']] for ci in fam['childIdxs']])
            poly = plt.Polygon(pts, closed=True, facecolor=colors[fam['layer'] % len(colors)], alpha=0.15, edgecolor=colors[fam['layer'] % len(colors)])
            ax.add_patch(poly)

    shown_lambda = set()
    for n in nodeList:
        s = n['layer']
        ax.plot(n['x'], n['y'], 'o', color=colors[s % len(colors)], markersize=6, markeredgecolor='black', zorder=5)
        
        if s == 2 and s not in shown_lambda:
            lam_s = best['d_L'] + best['eta_list'][0]
            circ = plt.Circle((n['x'], n['y']), lam_s, color='#e63946', fill=False, linestyle=':', alpha=0.3, linewidth=1.5, zorder=4)
            ax.add_patch(circ)
            ax.text(n['x'], n['y'] + lam_s + 0.1, f"$\\lambda_2 \geq {lam_s:.1f}$", color='#e63946', fontsize=12, ha='center', va='bottom')
            shown_lambda.add(s)
            
        elif s > 2 and s not in shown_lambda:
            eta_prev = best['eta_list'][s-3]
            M_prev = best['M_tuple'][s-3]
            lam_s = eta_prev * (2 * np.sin(np.pi / M_prev) + best['alpha'])
            circ = plt.Circle((n['x'], n['y']), lam_s, color='#e63946', fill=False, linestyle=':', alpha=0.3, linewidth=1.5, zorder=4)
            ax.add_patch(circ)
            ax.text(n['x'], n['y'] + lam_s + 0.1, f"$\\lambda_{{{s}}} \geq {lam_s:.1f}$", color='#e63946', fontsize=12, ha='center', va='bottom')
            shown_lambda.add(s)

    plt.title(f"Optimized Swarm Snapshot (N={best['N']}, $\\lambda=${best['lambda']:.1f}m)", color='white', fontsize=14)
    limit = (R_L if N_1 > 2 else best['d_L'] / 2.0) + best['lambda'] * 1.5
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.axis('off')
    plt.tight_layout()

if __name__ == "__main__":
    run_swarm_optimizer(N_desired=1000, r_a=1000.0, delta_margin=10.1)