import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, Wedge

# --- Configuration ---
ARENA_SIZE = 2.0 
DT = 0.05             
ROBOT_RADIUS = 0.1    
SAFETY_MARGIN = 0.1

MU = 1.0  
TAU = 4.0 

# --- Classes ---

class Obstacle:
    def __init__(self, pos, vel, radius):
        self.pos = np.array(pos, dtype=float)
        self.vel = np.array(vel, dtype=float)
        self.radius = radius

    def update(self, dt):
        self.pos += self.vel * dt
        for i in range(2):
            if abs(self.pos[i]) > ARENA_SIZE:
                self.vel[i] *= -1
                self.pos[i] = np.sign(self.pos[i]) * ARENA_SIZE

class VirtualTarget:
    def __init__(self, start_pos, goal_pos):
        self.pos = np.array(start_pos, dtype=float)
        self.trail_x = [start_pos[0]]
        self.trail_y = [start_pos[1]]
        total_dist = np.linalg.norm(np.array(goal_pos) - self.pos)
        self.req_speed = (MU * total_dist) / TAU
        
        self.debug_info = {
            "cones": [],
            "v_desired": np.zeros(2),
            "v_safe": np.zeros(2),
            "local_vicinity": 2.0,
            "r_effectives": [] # Store effective radii for viz
        }

    def get_safe_velocity(self, v_desired, obstacles):
        speed = np.linalg.norm(v_desired)
        
        # Pre-fill default radii to avoid index errors
        default_r = [obs.radius + ROBOT_RADIUS + SAFETY_MARGIN for obs in obstacles]
        self.debug_info["r_effectives"] = default_r
        self.debug_info["v_desired"] = v_desired.copy() if speed > 0 else np.zeros(2)
        self.debug_info["cones"] = [] 
        
        if speed < 1e-4: 
            self.debug_info["v_safe"] = np.zeros(2)
            return v_desired

        heading_desired = np.arctan2(v_desired[1], v_desired[0])
        
        R_LOCAL_VICINITY = 2.0  
        # --- TUNING: REDUCED LOOKAHEAD ---
        T_LOOKAHEAD = 0.5  # Reduced from 1.0 to 0.5 to stop the "180 degree panic"
        self.debug_info["local_vicinity"] = R_LOCAL_VICINITY

        intervals = []
        current_r_effectives = default_r.copy()
        
        for i, obs in enumerate(obstacles):
            vec_to_obs = obs.pos - self.pos
            dist = np.linalg.norm(vec_to_obs)
            
            # Dynamic Safety Calc
            rel_vel = obs.vel - v_desired 
            v_approach = -np.dot(rel_vel, vec_to_obs) / (dist + 1e-6)
            dynamic_padding = max(0, v_approach * T_LOOKAHEAD)
            r_effective = obs.radius + ROBOT_RADIUS + SAFETY_MARGIN + dynamic_padding
            
            # Store for Viz
            current_r_effectives[i] = r_effective

            # 1. Local Vicinity Filter
            if dist > R_LOCAL_VICINITY:
                continue 

            # 2. Cone Construction
            phi = np.arctan2(vec_to_obs[1], vec_to_obs[0])
            
            if dist < 1e-6: dist = 1e-6
            ratio = r_effective / dist
            
            # If touching effective radius, block 180 degrees (Wall)
            if ratio >= 0.999:
                beta = np.pi / 2 
            else:
                beta = np.arcsin(ratio)
            
            start = phi - beta
            end = phi + beta
            
            if start < -np.pi:
                intervals.append((start + 2*np.pi, np.pi))
                intervals.append((-np.pi, end))
            elif end > np.pi:
                intervals.append((start, np.pi))
                intervals.append((-np.pi, end - 2*np.pi))
            else:
                intervals.append((start, end))

        self.debug_info["r_effectives"] = current_r_effectives

        # 3. Merge Intervals
        if not intervals:
            self.debug_info["v_safe"] = v_desired
            return v_desired

        intervals.sort(key=lambda x: x[0])
        merged = []
        if intervals:
            curr_start, curr_end = intervals[0]
            for next_start, next_end in intervals[1:]:
                if next_start < curr_end: 
                    curr_end = max(curr_end, next_end)
                else:
                    merged.append((curr_start, curr_end))
                    curr_start, curr_end = next_start, next_end
            merged.append((curr_start, curr_end))

        self.debug_info["cones"] = merged

        # 4. Find Best Heading
        is_blocked = False
        for start, end in merged:
            if start <= heading_desired <= end:
                is_blocked = True
                break
        
        if not is_blocked:
            self.debug_info["v_safe"] = v_desired
            return v_desired

        best_heading = heading_desired
        min_deviation = float('inf')
        
        for start, end in merged:
            for candidate in [start, end]:
                diff = np.arctan2(np.sin(candidate - heading_desired), np.cos(candidate - heading_desired))
                if abs(diff) < min_deviation:
                    min_deviation = abs(diff)
                    best_heading = candidate

        v_res = np.array([np.cos(best_heading), np.sin(best_heading)]) * speed
        self.debug_info["v_safe"] = v_res
        return v_res

    def update(self, goal_pos, obstacles, dt):
        disp = goal_pos - self.pos
        dist = np.linalg.norm(disp)
        if dist > 1e-3:
            v_raw = (disp / dist) * self.req_speed
        else:
            v_raw = np.zeros(2)
        v_safe = self.get_safe_velocity(v_raw, obstacles)
        self.pos += v_safe * dt
        self.trail_x.append(self.pos[0])
        self.trail_y.append(self.pos[1])
        if len(self.trail_x) > 100:
            self.trail_x.pop(0)
            self.trail_y.pop(0)

# --- Simulation Setup ---
start_pos = [-1.5, 1.5]
goal_pos = np.array([1.5, -1.5])
ghost = VirtualTarget(start_pos, goal_pos) 

obstacles = []
for _ in range(5):
    pos = np.random.uniform(-1, 1, 2)
    vel = np.random.uniform(-0.5, 0.5, 2)
    radius = np.random.uniform(0.15, 0.3)
    obstacles.append(Obstacle(pos, vel, radius))

# --- VISUALIZATION ---
fig, ax = plt.subplots(figsize=(8,8))
ax.set_xlim(-ARENA_SIZE, ARENA_SIZE)
ax.set_ylim(-ARENA_SIZE, ARENA_SIZE)
ax.set_aspect('equal')
ax.grid(True)
ax.set_title("Agent-Centric Collision Cones")

goal_marker, = ax.plot([], [], 'r*', markersize=15, label='Goal')
ghost_marker, = ax.plot([], [], 'go', markersize=10, zorder=10, label='Virtual Target')
trail_line, = ax.plot([], [], 'g-', alpha=0.5, linewidth=1)

obstacle_patches = []
for obs in obstacles:
    patch = plt.Circle(obs.pos, obs.radius, color='gray', alpha=0.8, zorder=5)
    ax.add_patch(patch)
    obstacle_patches.append(patch)

# VISUALIZE THE EXPANSION CAUSING THE 180 CONE
expanded_patches = []
for obs in obstacles:
    # Red Dashed Circle = Effective Radius (Obstacle + Robot + Padding)
    patch = plt.Circle(obs.pos, obs.radius, fill=False, linestyle='--', color='red', alpha=0.5, label='Effective Radius')
    ax.add_patch(patch)
    expanded_patches.append(patch)

local_vicinity_circle = Circle((0,0), 2.0, fill=False, linestyle='--', color='black', alpha=0.4, label="Local Vicinity")
ax.add_patch(local_vicinity_circle)

q_desired = ax.quiver(0, 0, 0, 0, color='blue', scale=1, scale_units='xy', angles='xy', width=0.012, label='Desired')
q_safe = ax.quiver(0, 0, 0, 0, color='lime', scale=1, scale_units='xy', angles='xy', width=0.012, label='Safe')

cone_patches = []

def animate(frame):
    for i, (obs, patch, expand_patch) in enumerate(zip(obstacles, obstacle_patches, expanded_patches)):
        obs.update(DT)
        patch.center = obs.pos
        expand_patch.center = obs.pos
        # Update expansion size from debug info
        if ghost.debug_info["r_effectives"]:
            expand_patch.set_radius(ghost.debug_info["r_effectives"][i])

    ghost.update(goal_pos, obstacles, DT)

    goal_marker.set_data([goal_pos[0]], [goal_pos[1]])
    ghost_marker.set_data([ghost.pos[0]], [ghost.pos[1]])
    trail_line.set_data(ghost.trail_x, ghost.trail_y)
    
    local_vicinity_circle.center = ghost.pos
    local_vicinity_circle.set_radius(ghost.debug_info["local_vicinity"])

    v_des = ghost.debug_info["v_desired"]
    v_safe = ghost.debug_info["v_safe"]
    SCALE = 0.6
    q_desired.set_offsets([ghost.pos[0], ghost.pos[1]])
    q_desired.set_UVC(v_des[0]*SCALE, v_des[1]*SCALE)
    q_safe.set_offsets([ghost.pos[0], ghost.pos[1]])
    q_safe.set_UVC(v_safe[0]*SCALE, v_safe[1]*SCALE)

    global cone_patches
    for wedge in cone_patches:
        wedge.remove()
    cone_patches = []
    
    CONE_LENGTH = 2.0 
    for (start, end) in ghost.debug_info["cones"]:
        deg_start = np.degrees(start)
        deg_end = np.degrees(end)
        w = Wedge(ghost.pos, CONE_LENGTH, deg_start, deg_end, color='red', alpha=0.2, width=CONE_LENGTH)
        ax.add_patch(w)
        cone_patches.append(w)

    return [ghost_marker, trail_line, goal_marker, local_vicinity_circle, q_desired, q_safe] + obstacle_patches + expanded_patches + cone_patches

ani = animation.FuncAnimation(fig, animate, frames=200, interval=50, blit=False)
# Fix legend dupes
handles, labels = plt.gca().get_legend_handles_labels()
by_label = dict(zip(labels, handles))
plt.legend(by_label.values(), by_label.keys(), loc='upper right')
plt.show()