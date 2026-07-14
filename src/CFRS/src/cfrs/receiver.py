import math, os, socket, struct, threading, time, zlib, numpy as np, pygame, moderngl

# ─── Configuration ────────────────────────────────────────────────
WINDOW_WIDTH, WINDOW_HEIGHT = 540, 880
ARENA_WIDTH, ARENA_HEIGHT   = 2.73, 4.40
UDP_IP, UDP_PORT             = "0.0.0.0", 5005
FULLSCREEN, MONITOR_INDEX, ENABLE_WARP = False, 0, False
WARP_TL, WARP_TR, WARP_BL, WARP_BR    = 30.0, 30.0, 30.0, 30.0
ROBOT_RADIUS      = 0.12
LEADER_RADIUS     = 0.10
LEADER_DOT_RADIUS = 0.02
BORDER_WIDTH      = 10
ARROW_SIZE, ARROW_SPEED    = 0.045, 0.4
TRAJECTORY_MAX_POINTS      = 500
TRAJECTORY_SAMPLE_INTERVAL = 0.05

# ─── Mission state codes (must match broadcast_udp in mission_utility.cpp) ───
STATE_SPLAY        = 1
STATE_LDAG_VIZ     = 2
STATE_RIGIDITY_VIZ = 3

# ─── LDAG topology (n=14, k=3, n_l=2) ────────────────────────────
# T1: L1→{3,4,5}→{6,7,8}   T2: L2→{9,10,11}→{12,13,14}
LDAG_PARENT = {
    1:0,  2:0,
    3:1,  4:1,  5:1,
    9:2,  10:2, 11:2,
    6:3,  7:4,  8:5,
    12:9, 13:10, 14:11,
}
LDAG_DEPTH = {
    1:1,  2:1,
    3:2,  4:2,  5:2,   9:2,  10:2, 11:2,
    6:3,  7:3,  8:3,  12:3,  13:3, 14:3,
}
# Cross-family maintenance link targets
LDAG_SECOND_PARENT = {
    3:2,   4:2,   5:2,         # depth-2 T1 → other leader
    9:1,   10:1,  11:1,        # depth-2 T2 → other leader
    6:4,   7:5,   8:9,         # depth-3 T1
    12:10, 13:11, 14:3,        # depth-3 T2
}
# Sensing ranges [m] per follower
LDAG_SENSING_RANGE = {
    3:2.850,  4:2.850,  5:2.850,
    9:2.850,  10:2.850, 11:2.850,
    6:2.173,  7:2.173,  8:4.327,
    12:2.173, 13:2.173, 14:4.327,
}
LEADERS    = [1, 2]
FOLLOWERS  = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
ALL_AGENTS = list(range(1, 15))
EDGES      = [(c, LDAG_PARENT[c]) for c in ALL_AGENTS if LDAG_PARENT[c] != 0]
DEPTH_COLORS = {
    1: (1.0, 0.0,  0.0,  1.0),
    2: (0.0, 0.4,  1.0,  1.0),
    3: (0.0, 0.85, 0.0,  1.0),
}

# ─── LDAG_VIZ story config ───────────────────────────────────────
# Agents that get the full sensing-range demo. Add as many as needed.
LDAG_VIZ_DEMO_AGENTS: list = [3, 9]

# Story phase durations [seconds] — tune freely
LDAG_RINGS_ONLY_DUR   = 3.0    # rings with no labels
LDAG_NUMBERING_INT    = 1.2    # delay between each label appearing (LDAG BFS order)
LDAG_DEMO_BLINK_DUR   = 2.0    # ring blinks before sensing circle appears
LDAG_DEMO_SENSING_DUR = 8.0    # sensing circle + all in-range edges shown
LDAG_DEMO_FADE_DUR    = 2.5    # non-parent edges + sensing ring fade out
LDAG_DEMO_PARENT_DUR  = 2.0    # parent edge only, no sensing ring
LDAG_BRANCH_EDGE_DUR  = 1.8    # time to grow each edge during tree traversal
LDAG_BRANCH_PAUSE_DUR = 0.4    # pause between consecutive branches
LDAG_TREE_HOLD_DUR    = 6.0    # hold complete tree at end before looping
LDAG_CROSS_DEMO_DUR   = 6.0    # per demo agent: sensing ring + 2nd-parent dashed edge

# Per-agent viz circle radius override [m]. Agents not listed use ROBOT_RADIUS / LEADER_RADIUS.
BOT_RADIUS: dict = {
    # 13: 0.13,
    # 14: 0.13,
}

# Per-agent position correction in arena metres (dx, dy).
# Tune these to compensate for MoCap calibration offset on hardware agents.
# Agents not listed here get (0, 0).
AGENT_OFFSET: dict = {
    # 13: (0.0, 0.0),
    # 14: (0.0, 0.0),
}

# ─── CBF Collision Cone viz ───────────────────────────────────
# Keep these in sync with mission.cpp AgentCfg / Config.
CBF_ROBOT_RADIUS  = 0.105   # physical footprint radius (AgentCfg.radius)
CBF_MARGIN        = 0.05    # safety gap (cfg_.cbf_margin); r_ij = 2*radius + margin = 0.260 m
CBF_FAR           = 1.8     # cone shown for dist in (r_ij, CBF_FAR * r_ij)
# Cyan — not in the depth-layer palette (red/blue/green).
# Bright enough to show on a dark projector wall.
CONE_BORDER_COLOR = (1.0, 1.0, 0.0, 1.00)   # yellow border, fully opaque
CONE_FILL_COLOR   = (1.0, 1.0, 0.0, 0.22)   # yellow fill, translucent

# ─── Phase visibility alphas (tune for projector brightness) ──
# Increase these if ghost/done elements are not visible enough.
GHOST_ALPHA      = 0.40   # unrevealed bots in LDAG_VIZ / RIGIDITY_VIZ
DONE_EDGE_ALPHA  = 0.45   # completed cross-family dashed edges in LDAG_VIZ
SENSE_EDGE_ALPHA = 0.40   # "all sensed" edge burst (LDAG_VIZ phase 1)
DONE_CROSS_ALPHA = 0.50   # completed cross-family edges in RIGIDITY_VIZ

# ─── RIGIDITY_VIZ animation config ───────────────────────────────
RIGIDITY_EDGE_DUR   = 5.5   # time to grow each cross-family edge
RIGIDITY_EDGE_HOLD  = 1.5   # hold fully-grown edge before moving to next agent
RIGIDITY_PAUSE_DUR  = 0.8   # pause between consecutive agents
RIGIDITY_FINALE_DUR = 8.0   # hold all blinking edges at the end

# ─── LDAG_VIZ story timeline ─────────────────────────────────────

# Leaf-to-root branches for tree traversal: (leader, depth-2, depth-3)
def _compute_ldag_branches():
    out = []
    for leaf in FOLLOWERS:
        if LDAG_DEPTH[leaf] == 3:
            mid  = LDAG_PARENT[leaf]
            lead = LDAG_PARENT[mid]
            out.append((lead, mid, leaf))
    return out
LDAG_BRANCHES = _compute_ldag_branches()

# Numbering order: exhaust each tree fully (BFS within tree) before moving to next.
# T1: 1, 3, 4, 5, 6, 7, 8   →   T2: 2, 9, 10, 11, 12, 13, 14
def _tree_root(aid):
    n = aid
    while LDAG_DEPTH.get(n, 1) > 1:
        n = LDAG_PARENT[n]
    return n

def _build_numbering_order():
    # Leaders first (all of them), then exhaust each follower tree in BFS order.
    order = list(LEADERS)
    for leader in LEADERS:
        for d in sorted(set(v for v in LDAG_DEPTH.values() if v > 1)):
            for a in ALL_AGENTS:
                if LDAG_DEPTH.get(a, 0) == d and _tree_root(a) == leader:
                    order.append(a)
    return order

LDAG_NUMBERING_ORDER = _build_numbering_order()

def _build_ldag_story():
    """Linear timeline: list of (phase_name, t_start, t_end, payload_dict)."""
    events = []; t = 0.0
    def add(name, dur, payload=None):
        nonlocal t
        events.append((name, t, t + dur, payload or {})); t += dur
    add('rings_only', LDAG_RINGS_ONLY_DUR)
    add('numbering',  len(LDAG_NUMBERING_ORDER) * LDAG_NUMBERING_INT)
    for da in LDAG_VIZ_DEMO_AGENTS:
        add('demo_blink',   LDAG_DEMO_BLINK_DUR,   {'agent': da})
        add('demo_sensing', LDAG_DEMO_SENSING_DUR,  {'agent': da})
        add('demo_fade',    LDAG_DEMO_FADE_DUR,     {'agent': da})
        add('demo_parent',  LDAG_DEMO_PARENT_DUR,   {'agent': da})
    for branch in LDAG_BRANCHES:
        add('branch', len(branch) * LDAG_BRANCH_EDGE_DUR + LDAG_BRANCH_PAUSE_DUR,
            {'branch': branch})
    add('complete_tree', LDAG_TREE_HOLD_DUR)
    for da in LDAG_VIZ_DEMO_AGENTS:
        add('cross_demo', LDAG_CROSS_DEMO_DUR, {'agent': da})
    return events
LDAG_STORY = _build_ldag_story()

def _build_rigidity_story():
    """Demo agents first (with sensing ring), then all other followers, then finale."""
    events = []; t = 0.0
    def add(name, dur, payload=None):
        nonlocal t
        events.append((name, t, t + dur, payload or {})); t += dur
    demo_set = set(LDAG_VIZ_DEMO_AGENTS)
    for da in LDAG_VIZ_DEMO_AGENTS:
        if LDAG_SECOND_PARENT.get(da):
            add('cross_grow', RIGIDITY_EDGE_DUR + RIGIDITY_EDGE_HOLD, {'agent': da, 'demo': True})
            add('cross_pause', RIGIDITY_PAUSE_DUR)
    for fid in FOLLOWERS:
        if fid not in demo_set and LDAG_SECOND_PARENT.get(fid):
            add('cross_grow', RIGIDITY_EDGE_DUR + RIGIDITY_EDGE_HOLD, {'agent': fid, 'demo': False})
            add('cross_pause', RIGIDITY_PAUSE_DUR)
    add('rigidity_finale', RIGIDITY_FINALE_DUR)
    return events
RIGIDITY_STORY = _build_rigidity_story()

# ─── Shaders ─────────────────────────────────────────────────────
VERTEX_SHADER          = "#version 330\nin vec2 in_vert; in vec2 in_uv; out vec2 v_uv; void main(){v_uv=in_uv; gl_Position=vec4(in_vert,0,1);}"
WARP_FRAGMENT_SHADER   = "#version 330\nuniform sampler2D base_texture; uniform mat3 matrix_top; uniform mat3 matrix_bot; in vec2 v_uv; out vec4 f; void main(){mat3 m=(v_uv.y>=0.5)?matrix_top:matrix_bot; vec3 u=m*vec3(v_uv,1); vec2 uv=u.xy/u.z; f=(uv.x<0||uv.x>1||uv.y<0||uv.y>1)?vec4(0,0,0,1):texture(base_texture,uv);}"
CIRCLE_VERTEX_SHADER   = "#version 330\nin vec2 in_vert; uniform vec2 resolution; uniform vec2 offset; uniform mat2 transform; out vec2 v_uv; void main() { v_uv=in_vert; gl_Position=vec4((transform*in_vert+offset)/resolution*2.0-1.0, 0.0, 1.0); }"
CIRCLE_FRAGMENT_SHADER = "#version 330\nin vec2 v_uv; uniform vec4 color; uniform float thickness; out vec4 f_color; void main() { float d=length(v_uv); float aa=fwidth(d); float outer=1.0-smoothstep(1.0-aa, 1.0, d); float inner=smoothstep(1.0-thickness-aa, 1.0-thickness, d); float alpha=outer*inner; if(alpha<0.01) discard; f_color=vec4(color.rgb, color.a*alpha); }"
BORDER_VERTEX_SHADER   = "#version 330\nin vec2 in_vert; uniform vec2 resolution; uniform vec2 offset; uniform vec2 scale; void main() { gl_Position=vec4(((in_vert*scale)+offset)/resolution*2.0-1.0, 0.0, 1.0); }"
BORDER_FRAGMENT_SHADER = "#version 330\nuniform vec4 color; out vec4 f_color; void main() { f_color=color; }"
LINE_VERTEX_SHADER     = "#version 330\nin vec2 in_vert; uniform vec2 resolution; void main() { gl_Position=vec4(in_vert/resolution*2.0-1.0, 0.0, 1.0); }"
LINE_FRAGMENT_SHADER   = "#version 330\nuniform vec4 color; out vec4 f_color; void main() { f_color=color; }"
TEXTURE_VERTEX_SHADER  = "#version 330\nin vec2 in_vert; in vec2 in_uv; out vec2 v_uv; void main() { v_uv=in_uv; gl_Position=vec4(in_vert,0.0,1.0); }"
TEXTURE_FRAGMENT_SHADER= "#version 330\nuniform sampler2D tex; in vec2 v_uv; out vec4 f_color; void main() { f_color=texture(tex, v_uv); }"
TEXT_VERTEX_SHADER     = "#version 330\nin vec2 in_vert; in vec2 in_uv; uniform vec2 offset; uniform vec2 scale; uniform vec2 resolution; out vec2 v_uv; void main() { v_uv=in_uv; vec2 pos_px = in_vert * scale + offset; gl_Position = vec4(pos_px / resolution * 2.0 - 1.0, 0.0, 1.0); }"
TEXT_FRAGMENT_SHADER   = "#version 330\nuniform sampler2D tex; in vec2 v_uv; out vec4 f_color; void main() { f_color=texture(tex, v_uv); }"
ARROW_VERTEX_SHADER    = "#version 330\nin vec2 in_vert; uniform vec2 resolution; uniform vec2 offset; uniform mat2 transform; void main() { vec2 p=transform*in_vert+offset; gl_Position=vec4(p/resolution*2.0-1.0,0.0,1.0); }"
ARROW_FRAGMENT_SHADER  = "#version 330\nuniform vec4 color; out vec4 f_color; void main() { f_color=color; }"

# ─── Helpers ──────────────────────────────────────────────────────
def get_perspective_transform(src, dst):
    matrix, target = np.zeros((8, 8)), np.zeros(8)
    for i in range(4):
        x, y = src[i]; tx, ty = dst[i]
        matrix[2*i]   = [x, y, 1, 0, 0, 0, -x*tx, -y*tx]; target[2*i]   = tx
        matrix[2*i+1] = [0, 0, 0, x, y, 1, -x*ty, -y*ty]; target[2*i+1] = ty
    try: solution = np.linalg.solve(matrix, target)
    except np.linalg.LinAlgError: return np.eye(3, dtype=np.float32)
    return np.append(solution, 1.0).reshape((3, 3)).astype(np.float32)

def transform_mocap_to_projector(x_in, y_in):
    # Maps arena-frame coordinates (both Gazebo/odom and MoCap, which are calibrated
    # to the same arena frame) to projector pixel space.  Applied to all agents.
    return -0.985222 * y_in + 3.130542, 1.013514 * x_in - 0.047297

def draw_arrow(sx, sy, x1, y1, x2, y2, t_anim):
    dx, dy = x2-x1, y2-y1; L = (dx**2+dy**2)**0.5
    if L < 0.001: return []
    ux, uy = dx/L, dy/L; px, py = -uy, ux
    progress = t_anim % 1.0
    tip_x, tip_y = x1 + dx*progress, y1 + dy*progress
    b1x = tip_x - ARROW_SIZE*ux + ARROW_SIZE*0.5*px
    b1y = tip_y - ARROW_SIZE*uy + ARROW_SIZE*0.5*py
    b2x = tip_x - ARROW_SIZE*ux - ARROW_SIZE*0.5*px
    b2y = tip_y - ARROW_SIZE*uy - ARROW_SIZE*0.5*py
    return [tip_x*sx, tip_y*sy, b1x*sx, b1y*sy, tip_x*sx, tip_y*sy, b2x*sx, b2y*sy]

# ─── UDP receiver ─────────────────────────────────────────────────
class UDPReceiver:
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((UDP_IP, UDP_PORT)); self.sock.setblocking(False)
        self.running, self.data, self.lock = True, ({}, STATE_SPLAY), threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()
        print(f"Listening on {UDP_IP}:{UDP_PORT}...")
    def _worker(self):
        while self.running:
            try:
                data, _ = self.sock.recvfrom(4096)
                if len(data) < 12: continue
                sz = len(data) - 4; pay = data[:sz]
                if zlib.crc32(pay) == struct.unpack('I', data[sz:])[0]:
                    state, cnt = struct.unpack('<II', pay[:8])
                    bots, off = {}, 8
                    for _ in range(cnt):
                        if off + 12 > len(pay): break
                        aid, rx, ry = struct.unpack('<Iff', pay[off:off+12])
                        bots[aid] = (rx, ry); off += 12
                    with self.lock: self.data = (bots, state)
            except (BlockingIOError, Exception): time.sleep(0.001)
    def get_data(self):
        with self.lock: return self.data

class TextRenderer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.font = pygame.font.Font(None, 32)
        self.cache = {}
        legend_texts = ["Depth 1", "Depth 2", "Depth 3"]
        for txt in [str(i) for i in ALL_AGENTS] + legend_texts:
            s = self.font.render(txt, True, (255, 255, 255))
            d = pygame.image.tostring(s, 'RGBA', True)
            t = ctx.texture(s.get_size(), 4, d); t.use(0)
            self.cache[txt] = (t, s.get_width(), s.get_height())

def main():
    os.environ['SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS'] = '0'
    os.environ['SDL_VIDEO_FULLSCREEN_DISPLAY']     = str(MONITOR_INDEX)
    pygame.init()
    flags = pygame.OPENGL | pygame.DOUBLEBUF | (pygame.FULLSCREEN if FULLSCREEN else pygame.NOFRAME)
    pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), flags, display=MONITOR_INDEX)
    ctx = moderngl.create_context(); ctx.enable(moderngl.BLEND)
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    buf      = ctx.buffer(np.array([-1,1,0,1, -1,-1,0,0, 1,1,1,1, 1,-1,1,0], dtype='f4').tobytes())
    buf_unit = ctx.buffer(np.array([0,1,0,1,   0,0,0,0,  1,1,1,1, 1,0,1,0], dtype='f4').tobytes())
    buf_lines = ctx.buffer(reserve=65536)   # bigger buffer for sensing circles
    buf_arrow = ctx.buffer(reserve=4096)

    p_w   = ctx.program(vertex_shader=VERTEX_SHADER,         fragment_shader=WARP_FRAGMENT_SHADER)
    p_c   = ctx.program(vertex_shader=CIRCLE_VERTEX_SHADER,  fragment_shader=CIRCLE_FRAGMENT_SHADER)
    p_b   = ctx.program(vertex_shader=BORDER_VERTEX_SHADER,  fragment_shader=BORDER_FRAGMENT_SHADER)
    p_l   = ctx.program(vertex_shader=LINE_VERTEX_SHADER,    fragment_shader=LINE_FRAGMENT_SHADER)
    p_t   = ctx.program(vertex_shader=TEXTURE_VERTEX_SHADER, fragment_shader=TEXTURE_FRAGMENT_SHADER)
    p_a   = ctx.program(vertex_shader=ARROW_VERTEX_SHADER,   fragment_shader=ARROW_FRAGMENT_SHADER)
    p_txt = ctx.program(vertex_shader=TEXT_VERTEX_SHADER,    fragment_shader=TEXT_FRAGMENT_SHADER)

    v_w   = ctx.vertex_array(p_w,   [(buf,       '2f 2f', 'in_vert', 'in_uv')])
    v_c   = ctx.vertex_array(p_c,   [(buf,       '2f 8x', 'in_vert')])
    v_b   = ctx.vertex_array(p_b,   [(buf,       '2f 8x', 'in_vert')])
    v_l   = ctx.vertex_array(p_l,   [(buf_lines, '2f',    'in_vert')])
    v_t   = ctx.vertex_array(p_t,   [(buf,       '2f 2f', 'in_vert', 'in_uv')])
    v_a   = ctx.vertex_array(p_a,   [(buf_arrow, '2f',    'in_vert')])
    v_txt = ctx.vertex_array(p_txt, [(buf_unit,  '2f 2f', 'in_vert', 'in_uv')])

    base_img = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
    bg_tex   = ctx.texture((WINDOW_WIDTH, WINDOW_HEIGHT), 3, base_img.tobytes()); bg_tex.use(0)
    fbo      = ctx.framebuffer(color_attachments=[ctx.texture((WINDOW_WIDTH, WINDOW_HEIGHT), 3)])
    fbo_tex  = fbo.color_attachments[0]

    off_tl, off_tr, off_bl, off_br = [(v/100.0)*0.5 for v in (WARP_TL, WARP_TR, WARP_BL, WARP_BR)]
    src_t = np.float32([[0,1],[1,1],[1,0.5],[0,0.5]]); dst_t = np.float32([[0,1],[1,1],[1-off_tr,0.5],[0+off_tl,0.5]])
    src_b = np.float32([[0,0.5],[1,0.5],[1,0],[0,0]]); dst_b = np.float32([[0+off_bl,0.5],[1-off_br,0.5],[1,0],[0,0]])
    p_w['matrix_top'].write(get_perspective_transform(dst_t, src_t).T.tobytes())
    p_w['matrix_bot'].write(get_perspective_transform(dst_b, src_b).T.tobytes())
    p_w['base_texture'].value = 0
    p_c['resolution'].value = p_b['resolution'].value = p_l['resolution'].value = \
        p_a['resolution'].value = p_txt['resolution'].value = (WINDOW_WIDTH, WINDOW_HEIGHT)

    text_renderer = TextRenderer(ctx)
    rec, clock, running = UDPReceiver(), pygame.time.Clock(), True
    sx, sy = WINDOW_WIDTH / ARENA_WIDTH, WINDOW_HEIGHT / ARENA_HEIGHT

    trajectories     = {aid: [] for aid in ALL_AGENTS}
    last_sample_time = time.time()

    # ── per-state animation trackers ─────────────────────────────
    ldag_viz_start_t     = None   # wall-clock when LDAG_VIZ state was first received
    rigidity_viz_start_t = None   # wall-clock when RIGIDITY_VIZ state was first received
    prev_state           = None

    # ── draw helpers ──────────────────────────────────────────────
    def _write_lines(pts):
        if not pts: return
        buf_lines.write(np.array(pts, 'f4'))

    def draw_lines_raw(pts, color):
        if not pts: return
        _write_lines(pts)
        p_l['color'].value = color
        v_l.render(moderngl.LINES, vertices=len(pts) // 2)

    def draw_line_strip(pts, color):
        if len(pts) < 4: return
        _write_lines(pts)
        p_l['color'].value = color
        v_l.render(moderngl.LINE_STRIP, vertices=len(pts) // 2)

    def draw_robot_ring(wx, wy, d, thickness=None, alpha=1.0, radius=None):
        """Draw robot-body circle at (wx, wy) arena coords using the circle shader."""
        base = DEPTH_COLORS.get(d, (1, 1, 1, 1))
        col  = (base[0], base[1], base[2], alpha)
        rad   = radius if radius is not None else (LEADER_RADIUS if d == 1 else ROBOT_RADIUS)
        thick = thickness if thickness is not None else (0.20 if d == 1 else 0.15)
        M = np.array([[sx,0],[0,sy]],'f4') @ np.array([[rad,0],[0,rad]],'f4')
        p_c['color'].value = col; p_c['thickness'].value = thick
        p_c['transform'].write(M.T.tobytes()); p_c['offset'].value = (wx*sx, wy*sy)
        v_c.render(moderngl.TRIANGLE_STRIP)
        if d == 1:
            Md = np.array([[sx,0],[0,sy]],'f4') @ np.array([[LEADER_DOT_RADIUS,0],[0,LEADER_DOT_RADIUS]],'f4')
            p_c['color'].value = col; p_c['thickness'].value = 1.0
            p_c['transform'].write(Md.T.tobytes())
            v_c.render(moderngl.TRIANGLE_STRIP)

    def draw_sensing_ring(wx, wy, radius_m, col_rgba, alpha=0.30, n=60):
        """Draw large sensing-range circle in arena-metre space."""
        pts = []
        for i in range(n + 1):
            a = 2 * math.pi * i / n
            pts += [wx*sx + radius_m*sx*math.cos(a),
                    wy*sy + radius_m*sy*math.sin(a)]
        draw_line_strip(pts, (col_rgba[0], col_rgba[1], col_rgba[2], alpha))

    def draw_edge(ax, ay, bx, by, col_rgba, alpha=1.0):
        col = (col_rgba[0], col_rgba[1], col_rgba[2], alpha)
        draw_lines_raw([ax*sx, ay*sy, bx*sx, by*sy], col)

    def draw_dashed(ax, ay, bx, by, alpha=0.9, dash_m=0.07, gap_m=0.05, color=None):
        dx, dy = bx - ax, by - ay
        L = math.sqrt(dx*dx + dy*dy)
        if L < 0.001: return
        ux, uy = dx/L, dy/L
        pts, d = [], 0.0
        while d < L:
            d1 = min(d + dash_m, L)
            pts += [ax*sx + d*ux*sx,  ay*sy + d*uy*sy,
                    ax*sx + d1*ux*sx, ay*sy + d1*uy*sy]
            d = d1 + gap_m
        r, g, b = color[:3] if color is not None else (1.0, 1.0, 1.0)
        draw_lines_raw(pts, (r, g, b, alpha))

    def draw_agent_label(aid, wx, wy):
        lbl = str(aid)
        if lbl not in text_renderer.cache: return
        tex_obj, w, h = text_renderer.cache[lbl]
        d   = LDAG_DEPTH.get(aid, 1)
        rad = LEADER_RADIUS if d == 1 else ROBOT_RADIUS
        draw_x = wx*sx - rad*sy - 4 - w
        draw_y = wy*sy - h/2
        tex_obj.use(1); p_txt['tex'].value = 1
        p_txt['offset'].value = (draw_x, draw_y)
        p_txt['scale'].value  = (w, h)
        v_txt.render(moderngl.TRIANGLE_STRIP)

    def draw_border():
        p_b['color'].value = (1, 0, 0, 1)
        for s, o in [
            ((WINDOW_WIDTH/2, BORDER_WIDTH/2),  (WINDOW_WIDTH/2, WINDOW_HEIGHT-BORDER_WIDTH/2)),
            ((WINDOW_WIDTH/2, BORDER_WIDTH/2),  (WINDOW_WIDTH/2, BORDER_WIDTH/2)),
            ((BORDER_WIDTH/2, WINDOW_HEIGHT/2), (BORDER_WIDTH/2, WINDOW_HEIGHT/2)),
            ((BORDER_WIDTH/2, WINDOW_HEIGHT/2), (WINDOW_WIDTH-BORDER_WIDTH/2, WINDOW_HEIGHT/2))]:
            p_b['scale'].value, p_b['offset'].value = s, o
            v_b.render(moderngl.TRIANGLE_STRIP)

    def draw_cbf_cones(bots):
        """Draw CBF collision-cone wedges for all active agent pairs.

        Renders fill (TRIANGLES) then border (LINES) so the fill stays under
        every other element drawn after this call.  Cone geometry matches
        mission_utility.cpp publish_viz() exactly.
        """
        r_ij = CBF_ROBOT_RADIUS * 2.0 + CBF_MARGIN
        far   = CBF_FAR * r_ij
        fill_pts, line_pts = [], []
        aids = list(bots.keys())
        for aid_i in aids:
            wx_i, wy_i = bots[aid_i]
            for aid_j in aids:
                if aid_i == aid_j: continue
                wx_j, wy_j = bots[aid_j]
                dx, dy = wx_j - wx_i, wy_j - wy_i
                dist = math.sqrt(dx*dx + dy*dy)
                if dist <= r_ij or dist > far:
                    continue
                ang = math.atan2(dy, dx)
                phi = math.asin(min(r_ij / dist, 1.0))
                L   = math.sqrt(max(dist*dist - r_ij*r_ij, 0.0))
                hl  = L
                t1x = wx_i + hl * math.cos(ang + phi)
                t1y = wy_i + hl * math.sin(ang + phi)
                t2x = wx_i + hl * math.cos(ang - phi)
                t2y = wy_i + hl * math.sin(ang - phi)
                fill_pts += [wx_i*sx, wy_i*sy, t1x*sx, t1y*sy, t2x*sx, t2y*sy]
                line_pts += [wx_i*sx, wy_i*sy, t1x*sx, t1y*sy,
                             wx_i*sx, wy_i*sy, t2x*sx, t2y*sy]
        if fill_pts:
            _write_lines(fill_pts)
            p_l['color'].value = CONE_FILL_COLOR
            v_l.render(moderngl.TRIANGLES, vertices=len(fill_pts) // 2)
        if line_pts:
            _write_lines(line_pts)
            p_l['color'].value = CONE_BORDER_COLOR
            v_l.render(moderngl.LINES, vertices=len(line_pts) // 2)

    # ── render functions per state ────────────────────────────────

    def render_splay(bots, t):
        draw_cbf_cones(bots)
        t_anim = (t * ARROW_SPEED) % 1.0
        ctx.line_width = 3.0
        for d in [3, 2, 1]:
            col = DEPTH_COLORS[d]
            edge_pts, arrow_pts = [], []
            for (child, parent) in EDGES:
                if LDAG_DEPTH[child] != d: continue
                if child not in bots or parent not in bots: continue
                x1, y1 = bots[parent]; x2, y2 = bots[child]
                edge_pts += [x1*sx, y1*sy, x2*sx, y2*sy]
                arrow_pts += draw_arrow(sx, sy, x1, y1, x2, y2, t_anim)
            if edge_pts:
                p_l['color'].value = col
                buf_lines.write(np.array(edge_pts, 'f4'))
                v_l.render(moderngl.LINES, vertices=len(edge_pts)//2)
            if arrow_pts:
                p_a['color'].value = col
                p_a['transform'].write(np.eye(2, dtype='f4').T.tobytes())
                p_a['offset'].value = (0, 0)
                buf_arrow.write(np.array(arrow_pts, 'f4'))
                v_a.render(moderngl.LINES, vertices=len(arrow_pts)//2)
        # leader ring
        ctx.line_width = 4.0
        if all(l in bots for l in LEADERS):
            ring = []
            for i in range(len(LEADERS)):
                l1, l2 = LEADERS[i], LEADERS[(i+1) % len(LEADERS)]
                x1, y1 = bots[l1]; x2, y2 = bots[l2]
                ring += [x1*sx, y1*sy, x2*sx, y2*sy]
            p_l['color'].value = DEPTH_COLORS[1]
            buf_lines.write(np.array(ring, 'f4'))
            v_l.render(moderngl.LINES, vertices=len(ring)//2)
        # robot circles
        for aid, (wx, wy) in bots.items():
            if aid not in LDAG_DEPTH: continue
            draw_robot_ring(wx, wy, LDAG_DEPTH[aid], radius=BOT_RADIUS.get(aid, None))
        # labels
        for aid, (wx, wy) in bots.items():
            draw_agent_label(aid, wx, wy)

    def render_ldag_viz(bots, elapsed, t):
        t_anim      = (t * ARROW_SPEED) % 1.0
        blink_pulse = 0.5 + 0.5 * math.sin(2 * math.pi * 2.0 * t)  # 2 Hz ring blink

        # ── find current story phase ──────────────────────────────
        phase = 'done'; p_local = 0.0; p_data = {}
        for pname, pt0, pt1, ppayload in LDAG_STORY:
            if elapsed < pt1:
                phase = pname; p_local = elapsed - pt0; p_data = ppayload; break

        demo_agent = p_data.get('agent')

        # ── labels visible so far + current numbering agent ───────
        numbering_agent = None   # agent whose ring blinks while its label is being shown
        if phase == 'rings_only':
            labels_shown: set = set()
        elif phase == 'numbering':
            n = int(p_local / LDAG_NUMBERING_INT)
            if n < len(LDAG_NUMBERING_ORDER):
                numbering_agent = LDAG_NUMBERING_ORDER[n]
                labels_shown    = set(LDAG_NUMBERING_ORDER[:n + 1])  # include current
            else:
                labels_shown = set(LDAG_NUMBERING_ORDER)
        else:
            labels_shown = set(ALL_AGENTS)

        # ── committed branch edges (fully grown) ─────────────────
        committed_branch: set = set()   # (parent_id, child_id)
        for pname, pt0, pt1, ppayload in LDAG_STORY:
            if pname == 'branch':
                br = ppayload['branch']
                for ei in range(len(br) - 1):
                    if elapsed >= pt0 + (ei + 1) * LDAG_BRANCH_EDGE_DUR:
                        committed_branch.add((br[ei], br[ei + 1]))

        # ── all rings: always visible ─────────────────────────────
        ctx.line_width = 2.0
        for lid in LEADERS:
            if lid in bots:
                if (phase == 'numbering' and lid == numbering_agent) or \
                   (phase == 'cross_demo' and lid == demo_agent):
                    draw_robot_ring(*bots[lid], 1, alpha=blink_pulse, radius=BOT_RADIUS.get(lid, None))
                else:
                    draw_robot_ring(*bots[lid], 1, radius=BOT_RADIUS.get(lid, None))
        for fid in FOLLOWERS:
            if fid not in bots: continue
            d = LDAG_DEPTH[fid]
            is_blinking = (
                (phase == 'numbering' and fid == numbering_agent) or
                (phase in ('demo_blink','demo_sensing','demo_fade','demo_parent','cross_demo') and fid == demo_agent)
            )
            if is_blinking:
                draw_robot_ring(*bots[fid], d, alpha=blink_pulse, radius=BOT_RADIUS.get(fid, None))
            else:
                draw_robot_ring(*bots[fid], d, radius=BOT_RADIUS.get(fid, None))

        # leader inter-ring edge (always solid)
        if all(l in bots for l in LEADERS):
            ctx.line_width = 3.0
            for i in range(len(LEADERS)):
                l1, l2 = LEADERS[i], LEADERS[(i + 1) % len(LEADERS)]
                col = DEPTH_COLORS[1]
                draw_lines_raw([bots[l1][0]*sx, bots[l1][1]*sy,
                                bots[l2][0]*sx, bots[l2][1]*sy], col)

        # ── solid committed edges ─────────────────────────────────
        ctx.line_width = 2.5
        for (par, child) in committed_branch:
            if par in bots and child in bots:
                draw_edge(*bots[par], *bots[child], DEPTH_COLORS[LDAG_DEPTH[child]])

        # ── phase overlay ─────────────────────────────────────────
        if phase in ('rings_only', 'numbering', 'demo_blink', 'done'):
            pass  # nothing extra

        elif phase == 'demo_sensing':
            da = demo_agent
            if da in bots:
                wx, wy = bots[da]
                lam = LDAG_SENSING_RANGE.get(da, 2.85)
                col = DEPTH_COLORS[LDAG_DEPTH[da]]
                par = LDAG_PARENT[da]
                draw_sensing_ring(wx, wy, lam, col, alpha=1.0)  # full alpha — no reduction
                # non-parent in-range edges + incoming arrows at 0.9 alpha
                edge_pts, arr_pts = [], []
                for jid, (jx, jy) in bots.items():
                    if jid == da or jid == par: continue
                    if math.sqrt((jx - wx)**2 + (jy - wy)**2) <= lam:
                        edge_pts += [jx*sx, jy*sy, wx*sx, wy*sy]
                        arr_pts  += draw_arrow(sx, sy, jx, jy, wx, wy, t_anim)
                if edge_pts:
                    ctx.line_width = 2.0
                    p_l['color'].value = (col[0], col[1], col[2], 0.90)
                    buf_lines.write(np.array(edge_pts, 'f4'))
                    v_l.render(moderngl.LINES, vertices=len(edge_pts) // 2)
                if arr_pts:
                    p_a['color'].value = (col[0], col[1], col[2], 0.90)
                    p_a['transform'].write(np.eye(2, dtype='f4').T.tobytes())
                    p_a['offset'].value = (0, 0)
                    buf_arrow.write(np.array(arr_pts, 'f4'))
                    v_a.render(moderngl.LINES, vertices=len(arr_pts) // 2)
                # parent edge blinks to distinguish itself from the rest
                if par in bots:
                    px, py = bots[par]
                    ctx.line_width = 3.0
                    draw_edge(px, py, wx, wy, col, blink_pulse)
                    par_arr = draw_arrow(sx, sy, px, py, wx, wy, t_anim)
                    if par_arr:
                        p_a['color'].value = (col[0], col[1], col[2], blink_pulse)
                        p_a['transform'].write(np.eye(2, dtype='f4').T.tobytes())
                        p_a['offset'].value = (0, 0)
                        buf_arrow.write(np.array(par_arr, 'f4'))
                        v_a.render(moderngl.LINES, vertices=len(par_arr) // 2)

        elif phase == 'demo_fade':
            da = demo_agent
            if da in bots:
                wx, wy   = bots[da]
                lam      = LDAG_SENSING_RANGE.get(da, 2.85)
                col      = DEPTH_COLORS[LDAG_DEPTH[da]]
                par      = LDAG_PARENT[da]
                fade     = min(p_local / LDAG_DEMO_FADE_DUR, 1.0)  # 0 → 1
                # sensing ring fades out
                sense_a = 1.0 - fade
                if sense_a > 0.02:
                    draw_sensing_ring(wx, wy, lam, col, alpha=sense_a)
                # non-parent in-range edges fade out
                edge_pts = []
                for jid, (jx, jy) in bots.items():
                    if jid == da or jid == par: continue
                    if math.sqrt((jx - wx)**2 + (jy - wy)**2) <= lam:
                        edge_pts += [jx*sx, jy*sy, wx*sx, wy*sy]
                if edge_pts:
                    ctx.line_width = 2.0
                    p_l['color'].value = (col[0], col[1], col[2], 0.90 * (1.0 - fade))
                    buf_lines.write(np.array(edge_pts, 'f4'))
                    v_l.render(moderngl.LINES, vertices=len(edge_pts) // 2)
                # parent edge pulses while others fade out
                if par in bots:
                    ctx.line_width = 3.0
                    draw_edge(*bots[par], wx, wy, col, blink_pulse)

        elif phase == 'demo_parent':
            da = demo_agent
            if da in bots:
                par = LDAG_PARENT[da]
                if par in bots:
                    draw_edge(*bots[par], *bots[da], DEPTH_COLORS[LDAG_DEPTH[da]])

        elif phase == 'branch':
            br = p_data['branch']
            for ei in range(len(br) - 1):
                et0 = ei * LDAG_BRANCH_EDGE_DUR
                et1 = et0 + LDAG_BRANCH_EDGE_DUR
                if et0 <= p_local < et1:
                    if br[ei] in bots and br[ei + 1] in bots:
                        progress = (p_local - et0) / LDAG_BRANCH_EDGE_DUR
                        x1, y1  = bots[br[ei]]
                        x2, y2  = bots[br[ei + 1]]
                        col     = DEPTH_COLORS[LDAG_DEPTH[br[ei + 1]]]
                        ex = x1 + (x2 - x1) * progress
                        ey = y1 + (y2 - y1) * progress
                        ctx.line_width = 2.5
                        draw_edge(x1, y1, ex, ey, col)
                        # moving arrow along the growing segment
                        arr = draw_arrow(sx, sy, x1, y1, ex, ey, t_anim)
                        if arr:
                            p_a['color'].value = col
                            p_a['transform'].write(np.eye(2, dtype='f4').T.tobytes())
                            p_a['offset'].value = (0, 0)
                            buf_arrow.write(np.array(arr, 'f4'))
                            v_a.render(moderngl.LINES, vertices=len(arr) // 2)
                    break

        elif phase == 'cross_demo':
            da = demo_agent
            if da in bots:
                wx, wy = bots[da]
                lam    = LDAG_SENSING_RANGE.get(da, 2.85)
                col    = DEPTH_COLORS[LDAG_DEPTH[da]]
                sp     = LDAG_SECOND_PARENT.get(da)
                # sensing ring at full alpha
                draw_sensing_ring(wx, wy, lam, col, alpha=1.0)
                # 2nd parent: dashed blinking edge in layer colour + moving arrow
                if sp and sp in bots:
                    spx, spy = bots[sp]
                    ctx.line_width = 2.0
                    draw_dashed(wx, wy, spx, spy, alpha=blink_pulse, color=col)
                    arr = draw_arrow(sx, sy, wx, wy, spx, spy, t_anim)
                    if arr:
                        p_a['color'].value = (col[0], col[1], col[2], blink_pulse)
                        p_a['transform'].write(np.eye(2, dtype='f4').T.tobytes())
                        p_a['offset'].value = (0, 0)
                        buf_arrow.write(np.array(arr, 'f4'))
                        v_a.render(moderngl.LINES, vertices=len(arr) // 2)

        elif phase == 'complete_tree':
            ctx.line_width = 2.5
            for fid in FOLLOWERS:
                if fid not in bots: continue
                par = LDAG_PARENT[fid]
                if par in bots:
                    draw_edge(*bots[par], *bots[fid], DEPTH_COLORS[LDAG_DEPTH[fid]])

        # ── labels ────────────────────────────────────────────────
        for aid in labels_shown:
            if aid in bots:
                draw_agent_label(aid, *bots[aid])

    def render_rigidity_viz(bots, elapsed, t):
        t_anim      = (t * ARROW_SPEED) % 1.0
        blink_pulse = 0.5 + 0.5 * math.sin(2 * math.pi * 0.6 * t)

        # ── current story phase ───────────────────────────────────
        phase = 'done'; p_local = 0.0; p_data = {}
        for pname, pt0, pt1, ppayload in RIGIDITY_STORY:
            if elapsed < pt1:
                phase = pname; p_local = elapsed - pt0; p_data = ppayload; break

        cur_agent = p_data.get('agent')
        is_demo   = p_data.get('demo', False)

        # ── committed cross-family edges (cross_grow fully elapsed) ─
        committed_cross: set = set()
        for pname, pt0, pt1, ppayload in RIGIDITY_STORY:
            if pname == 'cross_grow' and elapsed >= pt1:
                da = ppayload['agent']
                sp = LDAG_SECOND_PARENT.get(da)
                if sp:
                    committed_cross.add((da, sp))

        # ── rings: solid; current growing agent blinks ───────────
        ctx.line_width = 2.0
        for lid in LEADERS:
            if lid in bots:
                draw_robot_ring(*bots[lid], 1, radius=BOT_RADIUS.get(lid, None))
        for fid in FOLLOWERS:
            if fid not in bots: continue
            d = LDAG_DEPTH[fid]
            if phase == 'cross_grow' and fid == cur_agent:
                draw_robot_ring(*bots[fid], d, alpha=blink_pulse, radius=BOT_RADIUS.get(fid, None))
            else:
                draw_robot_ring(*bots[fid], d, radius=BOT_RADIUS.get(fid, None))

        # leader inter-ring edge
        if all(l in bots for l in LEADERS):
            ctx.line_width = 3.0
            for i in range(len(LEADERS)):
                l1, l2 = LEADERS[i], LEADERS[(i + 1) % len(LEADERS)]
                col = DEPTH_COLORS[1]
                draw_lines_raw([bots[l1][0]*sx, bots[l1][1]*sy,
                                bots[l2][0]*sx, bots[l2][1]*sy], col)

        # tree edges always solid
        ctx.line_width = 2.5
        for fid in FOLLOWERS:
            if fid not in bots: continue
            par = LDAG_PARENT[fid]
            if par in bots:
                draw_edge(*bots[par], *bots[fid], DEPTH_COLORS[LDAG_DEPTH[fid]])

        # ── committed cross-family edges: blink + arrow ───────────
        def _draw_cross_edge(da, sp, alpha):
            if da not in bots or sp not in bots: return
            col = DEPTH_COLORS[LDAG_DEPTH[da]]
            draw_edge(*bots[da], *bots[sp], col, alpha)
            arr = draw_arrow(sx, sy, bots[da][0], bots[da][1],
                             bots[sp][0], bots[sp][1], t_anim)
            if arr:
                p_a['color'].value = (col[0], col[1], col[2], alpha)
                p_a['transform'].write(np.eye(2, dtype='f4').T.tobytes())
                p_a['offset'].value = (0, 0)
                buf_arrow.write(np.array(arr, 'f4'))
                v_a.render(moderngl.LINES, vertices=len(arr) // 2)

        # ── phase overlay ─────────────────────────────────────────
        if phase == 'cross_grow':
            da = cur_agent
            if da and da in bots:
                wx, wy = bots[da]
                col    = DEPTH_COLORS[LDAG_DEPTH[da]]
                sp     = LDAG_SECOND_PARENT.get(da)
                # demo agents: show sensing ring at full alpha
                if is_demo:
                    draw_sensing_ring(wx, wy, LDAG_SENSING_RANGE.get(da, 2.85), col, alpha=1.0)
                # growing cross-family edge — blinks even while growing
                if sp and sp in bots:
                    spx, spy = bots[sp]
                    progress = min(p_local / RIGIDITY_EDGE_DUR, 1.0)
                    ex = wx + (spx - wx) * progress
                    ey = wy + (spy - wy) * progress
                    ctx.line_width = 2.5
                    draw_edge(wx, wy, ex, ey, col, blink_pulse)
                    arr = draw_arrow(sx, sy, wx, wy, ex, ey, t_anim)
                    if arr:
                        p_a['color'].value = (col[0], col[1], col[2], blink_pulse)
                        p_a['transform'].write(np.eye(2, dtype='f4').T.tobytes())
                        p_a['offset'].value = (0, 0)
                        buf_arrow.write(np.array(arr, 'f4'))
                        v_a.render(moderngl.LINES, vertices=len(arr) // 2)

        elif phase == 'rigidity_finale':
            # reveal all cross-family edges at once — all blink together
            ctx.line_width = 2.5
            for fid in FOLLOWERS:
                sp = LDAG_SECOND_PARENT.get(fid)
                if sp:
                    _draw_cross_edge(fid, sp, blink_pulse)

        # labels
        for aid, (wx, wy) in bots.items():
            draw_agent_label(aid, wx, wy)

    # ── main loop ─────────────────────────────────────────────────
    while running:
        clock.tick(60)
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False

        raw_bots, state = rec.get_data()
        bots = {aid: transform_mocap_to_projector(
                        rx + AGENT_OFFSET.get(aid, (0.0, 0.0))[0],
                        ry + AGENT_OFFSET.get(aid, (0.0, 0.0))[1])
                for aid, (rx, ry) in raw_bots.items()}

        t = time.time()

        # reset animation timers on state transitions
        if state != prev_state:
            if state == STATE_LDAG_VIZ:
                ldag_viz_start_t = t
            elif prev_state == STATE_LDAG_VIZ:
                ldag_viz_start_t = None
            if state == STATE_RIGIDITY_VIZ:
                rigidity_viz_start_t = t
            elif prev_state == STATE_RIGIDITY_VIZ:
                rigidity_viz_start_t = None
            prev_state = state

        # trajectory sampling (only during SPLAY for clean traces)
        if state == STATE_SPLAY:
            ct = t
            if ct - last_sample_time >= TRAJECTORY_SAMPLE_INTERVAL:
                for aid in ALL_AGENTS:
                    if aid in bots:
                        trajectories[aid].append(bots[aid])
                        if len(trajectories[aid]) > TRAJECTORY_MAX_POINTS:
                            trajectories[aid].pop(0)
                last_sample_time = ct

        # ── render to FBO ─────────────────────────────────────────
        fbo.use(); ctx.clear(0, 0, 0, 1)
        bg_tex.use(0); p_t['tex'].value = 0; v_t.render(moderngl.TRIANGLE_STRIP)

        draw_border()

        if state == STATE_LDAG_VIZ:
            elapsed = (t - ldag_viz_start_t) if ldag_viz_start_t is not None else 0.0
            render_ldag_viz(bots, elapsed, t)

        elif state == STATE_RIGIDITY_VIZ:
            elapsed_r = (t - rigidity_viz_start_t) if rigidity_viz_start_t is not None else 0.0
            render_rigidity_viz(bots, elapsed_r, t)

        else:  # STATE_SPLAY (default)
            # trajectory traces
            ctx.line_width = 2.0
            for aid, traj in trajectories.items():
                if len(traj) < 2: continue
                r, g, b, _ = DEPTH_COLORS.get(LDAG_DEPTH.get(aid, 1), (1,1,1,1))
                p_l['color'].value = (r*0.55, g*0.55, b*0.55, 0.45)
                data = []
                for wx, wy in traj: data += [wx*sx, wy*sy]
                buf_lines.write(np.array(data, 'f4'))
                v_l.render(moderngl.LINE_STRIP, vertices=len(data)//2)
            render_splay(bots, t)

        ctx.screen.use(); ctx.clear(0, 0, 0)
        fbo_tex.use(0); p_w['base_texture'].value = 0
        (v_w if ENABLE_WARP else v_t).render(moderngl.TRIANGLE_STRIP)
        pygame.display.flip()

    pygame.quit()

if __name__ == "__main__": main()
