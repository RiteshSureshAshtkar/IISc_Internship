// ═══════════════════════════════════════════════════════════════
// UTILITY — included by mission.cpp after FormationNode is declared
// Contains: visualization (publish_viz) and CSV logging (log_csv)
// ═══════════════════════════════════════════════════════════════

// ── visualization helpers ────────────────────────────────────

static std::tuple<float,float,float> layer_color(int depth) {
    switch (depth) {
        case 1: return {1.0f, 0.0f, 0.0f};
        case 2: return {0.0f, 0.4f, 1.0f};
        case 3: return {0.0f, 0.85f, 0.0f};
        default: {
            float hue = std::fmod((depth - 4) * 0.6180339f + 0.5f, 1.0f);
            float s = 0.85f, v = 0.90f;
            int   hi = (int)(hue * 6.0f);
            float f  = hue * 6.0f - hi;
            float p  = v * (1.0f - s);
            float q  = v * (1.0f - s * f);
            float t  = v * (1.0f - s * (1.0f - f));
            switch (hi % 6) {
                case 0: return {v, t, p};
                case 1: return {q, v, p};
                case 2: return {p, v, t};
                case 3: return {p, q, v};
                case 4: return {t, p, v};
                default: return {v, p, q};
            }
        }
    }
}

// ── visualization ────────────────────────────────────────────

void FormationNode::publish_viz() {
    visualization_msgs::msg::MarkerArray ma;
    auto stamp = get_clock()->now();
    int mid = 0;

    // clear stale markers from previous frame
    visualization_msgs::msg::Marker del;
    del.action = visualization_msgs::msg::Marker::DELETEALL;
    ma.markers.push_back(del);

    constexpr int kCirclePts = 32;

    // per-layer: tree edges + robot footprint circles
    for (int d = 1; d <= dag_.max_depth; d++) {
        auto [cr, cg, cb] = layer_color(d);

        visualization_msgs::msg::Marker em;
        em.header.frame_id = "world"; em.header.stamp = stamp;
        em.ns = "layer_edges"; em.id = mid++;
        em.type   = visualization_msgs::msg::Marker::LINE_LIST;
        em.action = visualization_msgs::msg::Marker::ADD;
        em.scale.x = 0.02;
        em.color.r = cr; em.color.g = cg; em.color.b = cb; em.color.a = 0.85f;
        em.pose.orientation.w = 1.0;

        visualization_msgs::msg::Marker cm;
        cm.header.frame_id = "world"; cm.header.stamp = stamp;
        cm.ns = "robot_circles"; cm.id = mid++;
        cm.type   = visualization_msgs::msg::Marker::LINE_LIST;
        cm.action = visualization_msgs::msg::Marker::ADD;
        cm.scale.x = 0.015;
        cm.color.r = cr; cm.color.g = cg; cm.color.b = cb; cm.color.a = 1.0f;
        cm.pose.orientation.w = 1.0;

        for (int i = 1; i < dag_.n; i++) {
            if (dag_.depth[i] != d || !states_[i].valid) continue;

            int p = dag_.parent[i];
            if (p != 0 && states_[p].valid) {
                geometry_msgs::msg::Point pa, pb;
                pa.x = states_[p].pos.x(); pa.y = states_[p].pos.y(); pa.z = 0.05;
                pb.x = states_[i].pos.x(); pb.y = states_[i].pos.y(); pb.z = 0.05;
                em.points.push_back(pa); em.points.push_back(pb);
            }

            double cx = states_[i].pos.x(), cy = states_[i].pos.y();
            double viz_r = states_[i].radius + cfg_.cbf_margin / 2.0;
            for (int ki = 0; ki < kCirclePts; ki++) {
                double a0 = 2.0 * M_PI *  ki      / kCirclePts;
                double a1 = 2.0 * M_PI * (ki + 1) / kCirclePts;
                geometry_msgs::msg::Point p0, p1;
                p0.x = cx + viz_r * std::cos(a0);
                p0.y = cy + viz_r * std::sin(a0); p0.z = 0.05;
                p1.x = cx + viz_r * std::cos(a1);
                p1.y = cy + viz_r * std::sin(a1); p1.z = 0.05;
                cm.points.push_back(p0); cm.points.push_back(p1);
            }
        }
        ma.markers.push_back(em);
        ma.markers.push_back(cm);
    }

    // leader ring — same red as depth-1, heavier line
    {
        auto [cr, cg, cb] = layer_color(1);
        visualization_msgs::msg::Marker ring;
        ring.header.frame_id = "world"; ring.header.stamp = stamp;
        ring.ns = "leader_ring"; ring.id = mid++;
        ring.type   = visualization_msgs::msg::Marker::LINE_LIST;
        ring.action = visualization_msgs::msg::Marker::ADD;
        ring.scale.x = 0.03;
        ring.color.r = cr; ring.color.g = cg; ring.color.b = cb; ring.color.a = 1.0f;
        ring.pose.orientation.w = 1.0;
        for (size_t i = 0; i < dag_.leaders.size(); i++) {
            int l1 = dag_.leaders[i];
            int l2 = dag_.leaders[(i + 1) % dag_.leaders.size()];
            if (!states_[l1].valid || !states_[l2].valid) continue;
            geometry_msgs::msg::Point a, b;
            a.x = states_[l1].pos.x(); a.y = states_[l1].pos.y(); a.z = 0.05;
            b.x = states_[l2].pos.x(); b.y = states_[l2].pos.y(); b.z = 0.05;
            ring.points.push_back(a); ring.points.push_back(b);
        }
        ma.markers.push_back(ring);
    }

    // CBF collision cones
    visualization_msgs::msg::Marker cbf_lines;
    cbf_lines.header.frame_id = "world"; cbf_lines.header.stamp = stamp;
    cbf_lines.ns = "cbf_cone_lines"; cbf_lines.id = mid++;
    cbf_lines.type   = visualization_msgs::msg::Marker::LINE_LIST;
    cbf_lines.action = visualization_msgs::msg::Marker::ADD;
    cbf_lines.scale.x = 0.01;
    cbf_lines.color.r = 0.8; cbf_lines.color.g = 0.1; cbf_lines.color.b = 0.1; cbf_lines.color.a = 0.6;
    cbf_lines.pose.orientation.w = 1.0;

    visualization_msgs::msg::Marker cbf_wedges;
    cbf_wedges.header.frame_id = "world"; cbf_wedges.header.stamp = stamp;
    cbf_wedges.ns = "cbf_cone_wedges"; cbf_wedges.id = mid++;
    cbf_wedges.type   = visualization_msgs::msg::Marker::TRIANGLE_LIST;
    cbf_wedges.action = visualization_msgs::msg::Marker::ADD;
    cbf_wedges.scale.x = 1.0; cbf_wedges.scale.y = 1.0; cbf_wedges.scale.z = 1.0;
    cbf_wedges.color.r = 1.0; cbf_wedges.color.g = 0.6; cbf_wedges.color.b = 0.0; cbf_wedges.color.a = 0.25;
    cbf_wedges.pose.orientation.w = 1.0;

    for (int i = 1; i < dag_.n; i++) {
        if (!states_[i].valid) continue;
        Eigen::Vector2d ego_x = states_[i].pos;
        for (int j = 1; j < dag_.n; j++) {
            if (i == j || !states_[j].valid) continue;
            Eigen::Vector2d p_rel = states_[j].pos - ego_x;
            double dist = p_rel.norm();
            double r_ij = states_[i].radius + states_[j].radius + cfg_.cbf_margin;
            if (dist > r_ij && dist <= cfg_.cbf_far * r_ij) {
                double ang       = std::atan2(p_rel.y(), p_rel.x());
                double phi_angle = std::asin(r_ij / dist);
                double L         = std::sqrt(dist * dist - r_ij * r_ij);
                Eigen::Vector2d t1 = ego_x + (L / 2.0) * Eigen::Vector2d(std::cos(ang + phi_angle), std::sin(ang + phi_angle));
                Eigen::Vector2d t2 = ego_x + (L / 2.0) * Eigen::Vector2d(std::cos(ang - phi_angle), std::sin(ang - phi_angle));
                geometry_msgs::msg::Point p_ego, p_t1, p_t2;
                p_ego.x = ego_x.x(); p_ego.y = ego_x.y(); p_ego.z = 0.05;
                p_t1.x = t1.x(); p_t1.y = t1.y(); p_t1.z = 0.05;
                p_t2.x = t2.x(); p_t2.y = t2.y(); p_t2.z = 0.05;
                cbf_lines.points.push_back(p_ego); cbf_lines.points.push_back(p_t1);
                cbf_lines.points.push_back(p_ego); cbf_lines.points.push_back(p_t2);
                cbf_wedges.points.push_back(p_ego);
                cbf_wedges.points.push_back(p_t1);
                cbf_wedges.points.push_back(p_t2);
            }
        }
    }
    ma.markers.push_back(cbf_lines);
    ma.markers.push_back(cbf_wedges);

    // boundary rectangle
    {
        visualization_msgs::msg::Marker boundary;
        boundary.header.frame_id = "world"; boundary.header.stamp = stamp;
        boundary.ns = "boundary"; boundary.id = mid++;
        boundary.type   = visualization_msgs::msg::Marker::LINE_STRIP;
        boundary.action = visualization_msgs::msg::Marker::ADD;
        boundary.scale.x = 0.02;
        boundary.color.r = 1.0; boundary.color.g = 0.0; boundary.color.b = 0.0; boundary.color.a = 1.0f;
        boundary.pose.orientation.w = 1.0;
        for (auto [x, y] : std::initializer_list<std::pair<double,double>>{
                {0.23, 0.37}, {4.22, 0.37}, {4.22, 3.19}, {0.23, 3.19}, {0.23, 0.37}}) {
            geometry_msgs::msg::Point p;
            p.x = x; p.y = y; p.z = 0.0;
            boundary.points.push_back(p);
        }
        ma.markers.push_back(boundary);
    }

    // ── agent number labels ───────────────────────────────────────
    {
        auto stamp2 = get_clock()->now();
        for (int i = 1; i < dag_.n; i++) {
            if (!states_[i].valid) continue;
            visualization_msgs::msg::Marker m;
            m.header.frame_id = "world"; m.header.stamp = stamp2;
            m.ns = "agent_labels"; m.id = mid++;
            m.type   = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
            m.action = visualization_msgs::msg::Marker::ADD;
            m.pose.position.x = states_[i].pos.x();
            m.pose.position.y = states_[i].pos.y();
            m.pose.position.z = 0.25;
            m.pose.orientation.w = 1.0;
            m.scale.z = 0.15;
            auto [cr, cg, cb] = layer_color(dag_.depth[i]);
            m.color.r = cr; m.color.g = cg; m.color.b = cb; m.color.a = 1.0f;
            m.text = std::to_string(i);
            ma.markers.push_back(m);
        }
    }

    viz_pub_->publish(ma);
}

// ── UDP broadcast to projector receiver.py ───────────────────
// Packet layout (little-endian):
//   uint32 state | uint32 count | [ uint32 aid, float x, float y ] * count | uint32 crc32
// State: 1 = SPLAY.  CRC32 matches Python's zlib.crc32().

static uint32_t _crc32(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++)
            crc = (crc >> 1) ^ (0xEDB88320u & ~((crc & 1) - 1));
    }
    return ~crc;
}

void FormationNode::broadcast_udp() {
    if (udp_sock_ < 0) return;

    // throttle to ~30 Hz
    double now = now_sec();
    if (now - last_udp_t_ < 1.0 / 30.0) return;
    last_udp_t_ = now;

    uint32_t state;
    if      (mission_ == "LDAG_VIZ")      state = 2;
    else if (mission_ == "RIGIDITY_VIZ")  state = 3;
    else                                   state = 1;
    std::vector<std::tuple<uint32_t, float, float>> agents;
    for (int i = 1; i < dag_.n; i++) {
        if (!states_[i].valid) continue;
        agents.emplace_back(
            static_cast<uint32_t>(i),
            static_cast<float>(states_[i].pos.x()),
            static_cast<float>(states_[i].pos.y()));
    }
    uint32_t count = static_cast<uint32_t>(agents.size());

    size_t payload_sz = 8 + count * 12;
    std::vector<uint8_t> payload(payload_sz);
    memcpy(payload.data(),     &state, 4);
    memcpy(payload.data() + 4, &count, 4);
    size_t off = 8;
    for (auto& [aid, x, y] : agents) {
        memcpy(payload.data() + off,     &aid, 4); off += 4;
        memcpy(payload.data() + off,     &x,   4); off += 4;
        memcpy(payload.data() + off,     &y,   4); off += 4;
    }
    uint32_t crc = _crc32(payload.data(), payload_sz);

    std::vector<uint8_t> packet(payload_sz + 4);
    memcpy(packet.data(),            payload.data(), payload_sz);
    memcpy(packet.data() + payload_sz, &crc, 4);

    sendto(udp_sock_, packet.data(), packet.size(), 0,
           reinterpret_cast<struct sockaddr*>(&udp_bcast_addr_),
           sizeof(udp_bcast_addr_));
}

// ── LDAG_VIZ ─────────────────────────────────────────────────

// trace ancestry to depth-1 leader
static int ldag_tree_leader(int i, const LDAG& dag) {
    int c = i;
    while (dag.depth[c] > 1) c = dag.parent[c];
    return c;
}

// 1-indexed sibling rank of node p within its depth-layer in its own tree
static int ldag_parent_sibling_rank(int p, const LDAG& dag) {
    int tree  = ldag_tree_leader(p, dag);
    int depth = dag.depth[p];
    int rank  = 1;
    for (int j = 1; j < dag.n; j++)
        if (j < p && dag.depth[j] == depth && ldag_tree_leader(j, dag) == tree)
            rank++;
    return rank;
}

// minimum sensing range required for follower i to acquire its cross-family link
double FormationNode::ldag_sensing_range(int i) const {
    int s = dag_.depth[i];
    int p = dag_.parent[i];
    auto eta = [&](int r) { return cfg_.eta_0 * std::pow(alpha_, r - 1); };

    // parent is a leader → only one node in V_{s-1}^{T_l} → condition 3 (cross-tree)
    if (dag_.depth[p] == 1) {
        double lam = 2.0 * cfg_.eta_0 * std::sin(M_PI / cfg_.n_l);
        for (int r = 1; r <= s - 2; r++) lam += 2.0 * eta(r);
        lam += eta(s - 1);
        return lam;
    }

    int r = ldag_parent_sibling_rank(p, dag_);
    if (r < cfg_.k) {
        // Lemma (same-tree): condition 2
        return eta(s - 2) * (2.0 * std::sin(M_PI / cfg_.k) + alpha_);
    } else {
        // Lemma (adjacent-tree): condition 3
        double lam = 2.0 * cfg_.eta_0 * std::sin(M_PI / cfg_.n_l);
        for (int r2 = 1; r2 <= s - 2; r2++) lam += 2.0 * eta(r2);
        lam += eta(s - 1);
        return lam;
    }
}

// compute expected splay position for agent i (used as fallback when state not yet valid)
Eigen::Vector2d FormationNode::ldag_splay_pos(int i) const {
    if (i == 0) return states_[0].pos;
    Eigen::Vector2d ppos = ldag_splay_pos(dag_.parent[i]);
    double eta_s = cfg_.eta_0 * std::pow(alpha_, dag_.depth[i] - 1);
    double phi   = dag_.abs_theta[i] + cfg_.leader_theta_offset;
    return ppos + Eigen::Vector2d(eta_s * std::cos(phi), eta_s * std::sin(phi));
}

// second parent (cross-family target) for follower i — returns node index or -1
static int ldag_second_parent(int i, const LDAG& dag, int k) {
    int p    = dag.parent[i];
    int tree = ldag_tree_leader(i, dag);

    // parent is a leader → V_{s-1}^{T_l} = {leader only} → condition 3: other leader
    if (dag.depth[p] == 1) {
        for (int l : dag.leaders)
            if (l != tree) return l;
        return -1;
    }

    int r = ldag_parent_sibling_rank(p, dag);
    if (r < k) {
        // condition 2: rank r+1 in same tree at depth s-1
        int want = r + 1, cur_rank = 0;
        for (int j = 1; j < dag.n; j++)
            if (dag.depth[j] == dag.depth[p] && ldag_tree_leader(j, dag) == tree)
                if (++cur_rank == want) return j;
    } else {
        // condition 3: rank 1 in adjacent tree at depth s-1
        int adj = -1;
        for (size_t li = 0; li < dag.leaders.size(); li++)
            if (dag.leaders[li] == tree) { adj = dag.leaders[(li+1) % dag.leaders.size()]; break; }
        if (adj < 0) return -1;
        for (int j = 1; j < dag.n; j++)
            if (dag.depth[j] == dag.depth[p] && ldag_tree_leader(j, dag) == adj) return j;
    }
    return -1;
}

void FormationNode::publish_ldag_viz() {
    // Story-based LDAG_VIZ — mirrors receiver.py render_ldag_viz() exactly.
    // Phases: rings_only → numbering → [demo_blink/sensing/fade/parent]×demo_agents
    //         → branch×branches → complete_tree → [cross_demo]×demo_agents

    // ── story config (keep in sync with receiver.py) ─────────────
    static const std::vector<int> DEMO_AGENTS     = {3, 9};
    static const std::vector<int> NUMBERING_ORDER = {1,2,3,4,5,6,7,8,9,10,11,12,13,14};
    static const std::vector<std::vector<int>> BRANCHES = {
        {1,3,6},{1,4,7},{1,5,8},{2,9,12},{2,10,13},{2,11,14}
    };
    constexpr double RINGS_ONLY_DUR   = 3.0;
    constexpr double NUMBERING_INT    = 1.2;
    constexpr double DEMO_BLINK_DUR   = 2.0;
    constexpr double DEMO_SENSING_DUR = 8.0;
    constexpr double DEMO_FADE_DUR    = 2.5;
    constexpr double DEMO_PARENT_DUR  = 2.0;
    constexpr double BRANCH_EDGE_DUR  = 1.8;
    constexpr double BRANCH_PAUSE_DUR = 0.4;
    constexpr double TREE_HOLD_DUR    = 6.0;
    constexpr double CROSS_DEMO_DUR   = 6.0;
    constexpr int    CIRCLE_PTS       = 48;

    // ── build story once ─────────────────────────────────────────
    struct StoryEvent {
        std::string name; double t0, t1;
        int agent = -1;
        std::vector<int> branch;
    };
    static std::vector<StoryEvent> story;
    static bool story_built = false;
    if (!story_built) {
        double t = 0.0;
        auto add = [&](const std::string& nm, double dur, int ag = -1,
                       std::vector<int> br = {}) {
            story.push_back({nm, t, t + dur, ag, br}); t += dur;
        };
        add("rings_only", RINGS_ONLY_DUR);
        add("numbering",  (double)NUMBERING_ORDER.size() * NUMBERING_INT);
        for (int da : DEMO_AGENTS) {
            add("demo_blink",   DEMO_BLINK_DUR,   da);
            add("demo_sensing", DEMO_SENSING_DUR,  da);
            add("demo_fade",    DEMO_FADE_DUR,     da);
            add("demo_parent",  DEMO_PARENT_DUR,   da);
        }
        for (auto& br : BRANCHES)
            add("branch", (double)br.size() * BRANCH_EDGE_DUR + BRANCH_PAUSE_DUR, -1, br);
        add("complete_tree", TREE_HOLD_DUR);
        for (int da : DEMO_AGENTS)
            add("cross_demo", CROSS_DEMO_DUR, da);
        story_built = true;
    }

    double now = now_sec();
    if (ldag_viz_t_ < 0.0) ldag_viz_t_ = now;
    double elapsed = now - ldag_viz_t_;

    float blink_pulse = 0.5f + 0.5f * (float)std::sin(2.0 * M_PI * 2.0 * now);  // 2 Hz
    float t_anim      = (float)std::fmod(now * 0.4, 1.0);                          // arrow travel

    // ── find current phase ────────────────────────────────────────
    std::string phase = "done"; double p_local = 0.0;
    int p_agent = -1; std::vector<int> p_branch;
    for (auto& ev : story) {
        if (elapsed < ev.t1) {
            phase = ev.name; p_local = elapsed - ev.t0;
            p_agent = ev.agent; p_branch = ev.branch; break;
        }
    }
    if (phase == "done") {
        RCLCPP_INFO(get_logger(), "LDAG_VIZ complete — switching to SPLAY");
        mission_ = "SPLAY"; ldag_viz_t_ = -1.0;
        story.clear(); story_built = false;
        return;
    }

    // ── labels visible so far + current numbering agent ───────────
    std::set<int> labels_shown;
    int numbering_agent = -1;
    if (phase == "rings_only") {
        // none
    } else if (phase == "numbering") {
        int n = std::min((int)(p_local / NUMBERING_INT), (int)NUMBERING_ORDER.size() - 1);
        numbering_agent = NUMBERING_ORDER[n];
        for (int i = 0; i <= n; i++) labels_shown.insert(NUMBERING_ORDER[i]);
    } else {
        for (int a : NUMBERING_ORDER) labels_shown.insert(a);
    }

    // ── committed branch edges ────────────────────────────────────
    std::set<std::pair<int,int>> committed_branch;
    for (auto& ev : story) {
        if (ev.name == "branch") {
            for (int ei = 0; ei < (int)ev.branch.size() - 1; ei++) {
                if (elapsed >= ev.t0 + (double)(ei + 1) * BRANCH_EDGE_DUR)
                    committed_branch.insert({ev.branch[ei], ev.branch[ei + 1]});
            }
        }
    }

    // ── build marker array ────────────────────────────────────────
    visualization_msgs::msg::MarkerArray ma;
    auto stamp = get_clock()->now();
    int mid = 0;

    visualization_msgs::msg::Marker del;
    del.action = visualization_msgs::msg::Marker::DELETEALL;
    ma.markers.push_back(del);

    auto agent_pos = [&](int id) -> Eigen::Vector2d {
        return states_[id].valid ? states_[id].pos : ldag_splay_pos(id);
    };

    // ── marker helpers ────────────────────────────────────────────

    auto push_sphere = [&](const Eigen::Vector2d& p, float cr, float cg, float cb,
                           float a = 1.0f) {
        visualization_msgs::msg::Marker m;
        m.header.frame_id = "world"; m.header.stamp = stamp;
        m.ns = "lv_agents"; m.id = mid++;
        m.type = visualization_msgs::msg::Marker::SPHERE;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.position.x = p.x(); m.pose.position.y = p.y(); m.pose.position.z = 0.08;
        m.pose.orientation.w = 1.0;
        m.scale.x = m.scale.y = m.scale.z = 0.12;
        m.color.r = cr; m.color.g = cg; m.color.b = cb; m.color.a = a;
        ma.markers.push_back(m);
    };

    auto push_edge = [&](const Eigen::Vector2d& a, const Eigen::Vector2d& b,
                         float cr, float cg, float cb, float alpha = 1.0f,
                         float width = 0.025f) {
        visualization_msgs::msg::Marker m;
        m.header.frame_id = "world"; m.header.stamp = stamp;
        m.ns = "lv_edges"; m.id = mid++;
        m.type = visualization_msgs::msg::Marker::LINE_LIST;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.scale.x = width;
        m.color.r = cr; m.color.g = cg; m.color.b = cb; m.color.a = alpha;
        m.pose.orientation.w = 1.0;
        geometry_msgs::msg::Point pa, pb;
        pa.x = a.x(); pa.y = a.y(); pa.z = 0.06;
        pb.x = b.x(); pb.y = b.y(); pb.z = 0.06;
        m.points.push_back(pa); m.points.push_back(pb);
        ma.markers.push_back(m);
    };

    auto push_dashed = [&](const Eigen::Vector2d& a, const Eigen::Vector2d& b,
                           float cr, float cg, float cb, float alpha) {
        visualization_msgs::msg::Marker m;
        m.header.frame_id = "world"; m.header.stamp = stamp;
        m.ns = "lv_second"; m.id = mid++;
        m.type = visualization_msgs::msg::Marker::LINE_LIST;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.scale.x = 0.018f;
        m.color.r = cr; m.color.g = cg; m.color.b = cb; m.color.a = alpha;
        m.pose.orientation.w = 1.0;
        Eigen::Vector2d dir = b - a;
        double len = dir.norm();
        if (len < 1e-6) return;
        constexpr double DASH = 0.07, GAP = 0.05;
        for (double t = 0.0; t < 1.0; ) {
            double t1 = std::min(t + DASH / len, 1.0);
            Eigen::Vector2d v0 = a + t * dir, v1 = a + t1 * dir;
            geometry_msgs::msg::Point p0, p1;
            p0.x = v0.x(); p0.y = v0.y(); p0.z = 0.06;
            p1.x = v1.x(); p1.y = v1.y(); p1.z = 0.06;
            m.points.push_back(p0); m.points.push_back(p1);
            t = t1 + GAP / len;
        }
        ma.markers.push_back(m);
    };

    auto push_sensing_circle = [&](const Eigen::Vector2d& c, double radius,
                                   float cr, float cg, float cb, float alpha = 0.35f) {
        visualization_msgs::msg::Marker m;
        m.header.frame_id = "world"; m.header.stamp = stamp;
        m.ns = "lv_sensing"; m.id = mid++;
        m.type = visualization_msgs::msg::Marker::LINE_LIST;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.scale.x = 0.012f;
        m.color.r = cr; m.color.g = cg; m.color.b = cb; m.color.a = alpha;
        m.pose.orientation.w = 1.0;
        for (int ki = 0; ki < CIRCLE_PTS; ki++) {
            double a0 = 2.0 * M_PI *  ki      / CIRCLE_PTS;
            double a1 = 2.0 * M_PI * (ki + 1) / CIRCLE_PTS;
            geometry_msgs::msg::Point p0, p1;
            p0.x = c.x() + radius*std::cos(a0); p0.y = c.y() + radius*std::sin(a0); p0.z = 0.02;
            p1.x = c.x() + radius*std::cos(a1); p1.y = c.y() + radius*std::sin(a1); p1.z = 0.02;
            m.points.push_back(p0); m.points.push_back(p1);
        }
        ma.markers.push_back(m);
    };

    // Moving arrow: ARROW marker travelling along edge at t_pos (0-1)
    auto push_moving_arrow = [&](const Eigen::Vector2d& from, const Eigen::Vector2d& to,
                                 float cr, float cg, float cb, float alpha, float t_pos) {
        Eigen::Vector2d dir = to - from;
        double len = dir.norm();
        if (len < 0.05) return;
        constexpr double arrow_len = 0.10;
        double tail_t = (double)t_pos;
        double head_t = std::min(tail_t + arrow_len / len, 1.0);
        Eigen::Vector2d tail = from + tail_t * dir;
        Eigen::Vector2d head = from + head_t * dir;
        visualization_msgs::msg::Marker m;
        m.header.frame_id = "world"; m.header.stamp = stamp;
        m.ns = "lv_arrows"; m.id = mid++;
        m.type = visualization_msgs::msg::Marker::ARROW;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.orientation.w = 1.0;
        m.scale.x = 0.018f; m.scale.y = 0.035f; m.scale.z = 0.05f;
        m.color.r = cr; m.color.g = cg; m.color.b = cb; m.color.a = alpha;
        geometry_msgs::msg::Point pt, ph;
        pt.x = tail.x(); pt.y = tail.y(); pt.z = 0.07;
        ph.x = head.x(); ph.y = head.y(); ph.z = 0.07;
        m.points.push_back(pt); m.points.push_back(ph);
        ma.markers.push_back(m);
    };

    auto push_label = [&](int id, const Eigen::Vector2d& p) {
        visualization_msgs::msg::Marker m;
        m.header.frame_id = "world"; m.header.stamp = stamp;
        m.ns = "lv_labels"; m.id = mid++;
        m.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.position.x = p.x(); m.pose.position.y = p.y(); m.pose.position.z = 0.25;
        m.pose.orientation.w = 1.0;
        m.scale.z = 0.15;
        auto [cr, cg, cb] = layer_color(dag_.depth[id]);
        m.color.r = cr; m.color.g = cg; m.color.b = cb; m.color.a = 1.0f;
        m.text = std::to_string(id);
        ma.markers.push_back(m);
    };

    // ── rings: always visible ─────────────────────────────────────

    auto [lr, lg, lb] = layer_color(1);
    for (int lid : dag_.leaders) {
        bool blink = (phase == "numbering"  && lid == numbering_agent) ||
                     (phase == "cross_demo" && lid == p_agent);
        push_sphere(agent_pos(lid), lr, lg, lb, blink ? blink_pulse : 1.0f);
    }
    for (size_t li = 0; li < dag_.leaders.size(); li++) {
        int l1 = dag_.leaders[li], l2 = dag_.leaders[(li+1) % dag_.leaders.size()];
        push_edge(agent_pos(l1), agent_pos(l2), lr, lg, lb, 1.0f, 0.03f);
    }
    for (int fid : dag_.followers) {
        auto [cr, cg, cb] = layer_color(dag_.depth[fid]);
        bool blink = (phase == "numbering"    && fid == numbering_agent) ||
                     (phase == "demo_blink"   && fid == p_agent) ||
                     (phase == "demo_sensing" && fid == p_agent) ||
                     (phase == "demo_fade"    && fid == p_agent) ||
                     (phase == "demo_parent"  && fid == p_agent) ||
                     (phase == "cross_demo"   && fid == p_agent);
        push_sphere(agent_pos(fid), cr, cg, cb, blink ? blink_pulse : 1.0f);
    }

    // ── committed branch edges ────────────────────────────────────
    for (auto& [par, child] : committed_branch) {
        auto [cr, cg, cb] = layer_color(dag_.depth[child]);
        push_edge(agent_pos(par), agent_pos(child), cr, cg, cb);
    }

    // ── phase overlay ─────────────────────────────────────────────

    if (phase == "rings_only" || phase == "numbering" || phase == "demo_blink") {
        // nothing extra beyond rings
    }

    else if (phase == "demo_sensing") {
        int da  = p_agent;
        int par = dag_.parent[da];
        auto [cr, cg, cb] = layer_color(dag_.depth[da]);
        Eigen::Vector2d dpos = agent_pos(da);
        double lam = ldag_sensing_range(da);
        push_sensing_circle(dpos, lam, cr, cg, cb, 1.0f);
        // non-parent in-range edges + moving arrows (incoming direction)
        for (int j = 1; j < dag_.n; j++) {
            if (j == da || j == par) continue;
            Eigen::Vector2d jpos = agent_pos(j);
            if ((jpos - dpos).norm() <= lam) {
                push_edge(jpos, dpos, cr, cg, cb, 0.9f);
                push_moving_arrow(jpos, dpos, cr, cg, cb, 0.9f, t_anim);
            }
        }
        // parent edge blinks
        push_edge(agent_pos(par), dpos, cr, cg, cb, blink_pulse, 0.03f);
        push_moving_arrow(agent_pos(par), dpos, cr, cg, cb, blink_pulse, t_anim);
    }

    else if (phase == "demo_fade") {
        int da  = p_agent;
        int par = dag_.parent[da];
        auto [cr, cg, cb] = layer_color(dag_.depth[da]);
        Eigen::Vector2d dpos = agent_pos(da);
        double lam  = ldag_sensing_range(da);
        float  fade = (float)std::min(p_local / DEMO_FADE_DUR, 1.0);
        float  sa   = 1.0f - fade;
        if (sa > 0.02f)
            push_sensing_circle(dpos, lam, cr, cg, cb, sa);
        // non-parent edges fade out
        for (int j = 1; j < dag_.n; j++) {
            if (j == da || j == par) continue;
            Eigen::Vector2d jpos = agent_pos(j);
            if ((jpos - dpos).norm() <= lam)
                push_edge(jpos, dpos, cr, cg, cb, 0.9f * (1.0f - fade));
        }
        // parent edge pulses
        push_edge(agent_pos(par), dpos, cr, cg, cb, blink_pulse, 0.03f);
    }

    else if (phase == "demo_parent") {
        int da  = p_agent;
        int par = dag_.parent[da];
        auto [cr, cg, cb] = layer_color(dag_.depth[da]);
        push_edge(agent_pos(par), agent_pos(da), cr, cg, cb);
    }

    else if (phase == "branch") {
        for (int ei = 0; ei < (int)p_branch.size() - 1; ei++) {
            double et0 = ei * BRANCH_EDGE_DUR;
            double et1 = et0 + BRANCH_EDGE_DUR;
            if (et0 <= p_local && p_local < et1) {
                float progress = (float)((p_local - et0) / BRANCH_EDGE_DUR);
                Eigen::Vector2d from = agent_pos(p_branch[ei]);
                Eigen::Vector2d to   = agent_pos(p_branch[ei + 1]);
                Eigen::Vector2d tip  = from + (double)progress * (to - from);
                auto [cr, cg, cb] = layer_color(dag_.depth[p_branch[ei + 1]]);
                push_edge(from, tip, cr, cg, cb);
                push_moving_arrow(from, tip, cr, cg, cb, 1.0f, t_anim);
                break;
            }
        }
    }

    else if (phase == "complete_tree") {
        for (int fid : dag_.followers) {
            auto [cr, cg, cb] = layer_color(dag_.depth[fid]);
            push_edge(agent_pos(dag_.parent[fid]), agent_pos(fid), cr, cg, cb);
        }
    }

    else if (phase == "cross_demo") {
        int da = p_agent;
        int sp = ldag_second_parent(da, dag_, cfg_.k);
        auto [cr, cg, cb] = layer_color(dag_.depth[da]);
        Eigen::Vector2d dpos = agent_pos(da);
        push_sensing_circle(dpos, ldag_sensing_range(da), cr, cg, cb, 1.0f);
        if (sp > 0) {
            push_dashed(dpos, agent_pos(sp), cr, cg, cb, blink_pulse);
            push_moving_arrow(dpos, agent_pos(sp), cr, cg, cb, blink_pulse, t_anim);
        }
    }

    // ── labels ────────────────────────────────────────────────────
    for (int a : labels_shown)
        push_label(a, agent_pos(a));

    // ── arena boundary ────────────────────────────────────────────
    {
        visualization_msgs::msg::Marker boundary;
        boundary.header.frame_id = "world"; boundary.header.stamp = stamp;
        boundary.ns = "boundary"; boundary.id = mid++;
        boundary.type   = visualization_msgs::msg::Marker::LINE_STRIP;
        boundary.action = visualization_msgs::msg::Marker::ADD;
        boundary.scale.x = 0.02;
        boundary.color.r = 1.0; boundary.color.g = 0.0; boundary.color.b = 0.0; boundary.color.a = 1.0f;
        boundary.pose.orientation.w = 1.0;
        for (auto [x, y] : std::initializer_list<std::pair<double,double>>{
                {0.23, 0.37}, {4.22, 0.37}, {4.22, 3.19}, {0.23, 3.19}, {0.23, 0.37}}) {
            geometry_msgs::msg::Point p;
            p.x = x; p.y = y; p.z = 0.0;
            boundary.points.push_back(p);
        }
        ma.markers.push_back(boundary);
    }

    viz_pub_->publish(ma);
}

// ── RIGIDITY_VIZ ─────────────────────────────────────────────
// Story-based: progressive cross-family edges with demo sensing rings,
// then all edges revealed at once in finale — mirrors receiver.py render_rigidity_viz().

void FormationNode::publish_rigidity_viz() {
    // ── story config ─────────────────────────────────────────────
    static const std::vector<int> DEMO_AGENTS = {3, 9};
    constexpr double EDGE_DUR   = 5.5;
    constexpr double EDGE_HOLD  = 1.5;
    constexpr double PAUSE_DUR  = 0.8;
    constexpr double FINALE_DUR = 8.0;
    constexpr int    CIRCLE_PTS = 32;

    // ── build story once ─────────────────────────────────────────
    struct StoryEvent {
        std::string name; double t0, t1;
        int agent = -1; bool demo = false;
    };
    static std::vector<StoryEvent> rv_story;
    static bool rv_built = false;
    if (!rv_built) {
        double t = 0.0;
        auto add = [&](const std::string& nm, double dur, int ag = -1, bool dm = false) {
            rv_story.push_back({nm, t, t + dur, ag, dm}); t += dur;
        };
        std::set<int> demo_set(DEMO_AGENTS.begin(), DEMO_AGENTS.end());
        for (int da : DEMO_AGENTS) {
            add("cross_grow", EDGE_DUR + EDGE_HOLD, da, true);
            add("cross_pause", PAUSE_DUR);
        }
        for (int fid : dag_.followers) {
            if (demo_set.count(fid)) continue;
            if (ldag_second_parent(fid, dag_, cfg_.k) > 0) {
                add("cross_grow", EDGE_DUR + EDGE_HOLD, fid, false);
                add("cross_pause", PAUSE_DUR);
            }
        }
        add("rigidity_finale", FINALE_DUR);
        rv_built = true;
    }

    double now = now_sec();
    if (rigidity_viz_t_ < 0.0) rigidity_viz_t_ = now;
    double elapsed = now - rigidity_viz_t_;

    float blink_pulse = 0.5f + 0.5f * (float)std::sin(2.0 * M_PI * 0.6 * now);  // 0.6 Hz
    float t_anim      = (float)std::fmod(now * 0.4, 1.0);

    // ── find current phase ────────────────────────────────────────
    std::string phase = "done"; double p_local = 0.0;
    int p_agent = -1; bool p_demo = false;
    for (auto& ev : rv_story) {
        if (elapsed < ev.t1) {
            phase = ev.name; p_local = elapsed - ev.t0;
            p_agent = ev.agent; p_demo = ev.demo; break;
        }
    }
    if (phase == "done") {
        rigidity_viz_t_ = -1.0;
        rv_story.clear(); rv_built = false;
        return;
    }

    // ── build marker array ────────────────────────────────────────
    visualization_msgs::msg::MarkerArray ma;
    auto stamp = get_clock()->now();
    int mid = 0;

    visualization_msgs::msg::Marker del;
    del.action = visualization_msgs::msg::Marker::DELETEALL;
    ma.markers.push_back(del);

    auto agent_pos = [&](int id) -> Eigen::Vector2d {
        return states_[id].valid ? states_[id].pos : ldag_splay_pos(id);
    };

    auto push_sphere = [&](const Eigen::Vector2d& p, float cr, float cg, float cb,
                           float a = 1.0f) {
        visualization_msgs::msg::Marker m;
        m.header.frame_id = "world"; m.header.stamp = stamp;
        m.ns = "rv_agents"; m.id = mid++;
        m.type = visualization_msgs::msg::Marker::SPHERE;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.position.x = p.x(); m.pose.position.y = p.y(); m.pose.position.z = 0.08;
        m.pose.orientation.w = 1.0;
        m.scale.x = m.scale.y = m.scale.z = 0.12;
        m.color.r = cr; m.color.g = cg; m.color.b = cb; m.color.a = a;
        ma.markers.push_back(m);
    };

    auto push_circle = [&](int id, float cr, float cg, float cb) {
        if (!states_[id].valid) return;
        visualization_msgs::msg::Marker m;
        m.header.frame_id = "world"; m.header.stamp = stamp;
        m.ns = "rv_circles"; m.id = mid++;
        m.type = visualization_msgs::msg::Marker::LINE_LIST;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.scale.x = (dag_.depth[id] == 1) ? 0.025f : 0.015f;
        m.color.r = cr; m.color.g = cg; m.color.b = cb; m.color.a = 1.0f;
        m.pose.orientation.w = 1.0;
        double cx = states_[id].pos.x(), cy = states_[id].pos.y();
        double viz_r = states_[id].radius + cfg_.cbf_margin / 2.0;
        for (int ki = 0; ki < CIRCLE_PTS; ki++) {
            double a0 = 2.0 * M_PI *  ki      / CIRCLE_PTS;
            double a1 = 2.0 * M_PI * (ki + 1) / CIRCLE_PTS;
            geometry_msgs::msg::Point p0, p1;
            p0.x = cx + viz_r*std::cos(a0); p0.y = cy + viz_r*std::sin(a0); p0.z = 0.05;
            p1.x = cx + viz_r*std::cos(a1); p1.y = cy + viz_r*std::sin(a1); p1.z = 0.05;
            m.points.push_back(p0); m.points.push_back(p1);
        }
        ma.markers.push_back(m);
    };

    auto push_edge = [&](const Eigen::Vector2d& a, const Eigen::Vector2d& b,
                         float cr, float cg, float cb, float alpha = 1.0f) {
        visualization_msgs::msg::Marker m;
        m.header.frame_id = "world"; m.header.stamp = stamp;
        m.ns = "rv_edges"; m.id = mid++;
        m.type = visualization_msgs::msg::Marker::LINE_LIST;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.scale.x = 0.025f;
        m.color.r = cr; m.color.g = cg; m.color.b = cb; m.color.a = alpha;
        m.pose.orientation.w = 1.0;
        geometry_msgs::msg::Point pa, pb;
        pa.x = a.x(); pa.y = a.y(); pa.z = 0.06;
        pb.x = b.x(); pb.y = b.y(); pb.z = 0.06;
        m.points.push_back(pa); m.points.push_back(pb);
        ma.markers.push_back(m);
    };

    auto push_sensing_circle = [&](const Eigen::Vector2d& c, double radius,
                                   float cr, float cg, float cb, float alpha = 0.35f) {
        visualization_msgs::msg::Marker m;
        m.header.frame_id = "world"; m.header.stamp = stamp;
        m.ns = "rv_sensing"; m.id = mid++;
        m.type = visualization_msgs::msg::Marker::LINE_LIST;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.scale.x = 0.012f;
        m.color.r = cr; m.color.g = cg; m.color.b = cb; m.color.a = alpha;
        m.pose.orientation.w = 1.0;
        for (int ki = 0; ki < CIRCLE_PTS; ki++) {
            double a0 = 2.0 * M_PI *  ki      / CIRCLE_PTS;
            double a1 = 2.0 * M_PI * (ki + 1) / CIRCLE_PTS;
            geometry_msgs::msg::Point p0, p1;
            p0.x = c.x() + radius*std::cos(a0); p0.y = c.y() + radius*std::sin(a0); p0.z = 0.02;
            p1.x = c.x() + radius*std::cos(a1); p1.y = c.y() + radius*std::sin(a1); p1.z = 0.02;
            m.points.push_back(p0); m.points.push_back(p1);
        }
        ma.markers.push_back(m);
    };

    auto push_moving_arrow = [&](const Eigen::Vector2d& from, const Eigen::Vector2d& to,
                                 float cr, float cg, float cb, float alpha, float t_pos) {
        Eigen::Vector2d dir = to - from;
        double len = dir.norm();
        if (len < 0.05) return;
        constexpr double arrow_len = 0.10;
        double tail_t = (double)t_pos;
        double head_t = std::min(tail_t + arrow_len / len, 1.0);
        Eigen::Vector2d tail = from + tail_t * dir;
        Eigen::Vector2d head = from + head_t * dir;
        visualization_msgs::msg::Marker m;
        m.header.frame_id = "world"; m.header.stamp = stamp;
        m.ns = "rv_arrows"; m.id = mid++;
        m.type = visualization_msgs::msg::Marker::ARROW;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.orientation.w = 1.0;
        m.scale.x = 0.018f; m.scale.y = 0.035f; m.scale.z = 0.05f;
        m.color.r = cr; m.color.g = cg; m.color.b = cb; m.color.a = alpha;
        geometry_msgs::msg::Point pt, ph;
        pt.x = tail.x(); pt.y = tail.y(); pt.z = 0.07;
        ph.x = head.x(); ph.y = head.y(); ph.z = 0.07;
        m.points.push_back(pt); m.points.push_back(ph);
        ma.markers.push_back(m);
    };

    // ── leaders: sphere + circle + inter-ring edge (always solid) ─
    auto [lr2, lg2, lb2] = layer_color(1);
    for (int l : dag_.leaders) {
        push_sphere(agent_pos(l), lr2, lg2, lb2);
        push_circle(l, lr2, lg2, lb2);
    }
    for (size_t li = 0; li < dag_.leaders.size(); li++) {
        int l1 = dag_.leaders[li], l2 = dag_.leaders[(li+1) % dag_.leaders.size()];
        push_edge(agent_pos(l1), agent_pos(l2), lr2, lg2, lb2);
    }

    // ── followers: sphere + circle + tree edge (always solid) ─────
    for (int fid : dag_.followers) {
        auto [cr, cg, cb] = layer_color(dag_.depth[fid]);
        bool blink = (phase == "cross_grow" && fid == p_agent);
        push_sphere(agent_pos(fid), cr, cg, cb, blink ? blink_pulse : 1.0f);
        push_circle(fid, cr, cg, cb);
        push_edge(agent_pos(fid), agent_pos(dag_.parent[fid]), cr, cg, cb);
    }

    // ── phase overlay ─────────────────────────────────────────────

    if (phase == "cross_grow") {
        int da = p_agent;
        int sp = ldag_second_parent(da, dag_, cfg_.k);
        auto [cr, cg, cb] = layer_color(dag_.depth[da]);
        Eigen::Vector2d dpos = agent_pos(da);
        if (p_demo)
            push_sensing_circle(dpos, ldag_sensing_range(da), cr, cg, cb, 1.0f);
        if (sp > 0) {
            Eigen::Vector2d sppos = agent_pos(sp);
            float progress = (float)std::min(p_local / EDGE_DUR, 1.0);
            Eigen::Vector2d tip  = dpos + (double)progress * (sppos - dpos);
            push_edge(dpos, tip, cr, cg, cb, blink_pulse);
            push_moving_arrow(dpos, tip, cr, cg, cb, blink_pulse, t_anim);
        }
    }

    else if (phase == "rigidity_finale") {
        for (int fid : dag_.followers) {
            int sp = ldag_second_parent(fid, dag_, cfg_.k);
            if (sp <= 0) continue;
            auto [cr, cg, cb] = layer_color(dag_.depth[fid]);
            push_edge(agent_pos(fid), agent_pos(sp), cr, cg, cb, blink_pulse);
            push_moving_arrow(agent_pos(fid), agent_pos(sp), cr, cg, cb, blink_pulse, t_anim);
        }
    }

    // ── arena boundary ────────────────────────────────────────────
    {
        visualization_msgs::msg::Marker boundary;
        boundary.header.frame_id = "world"; boundary.header.stamp = stamp;
        boundary.ns = "boundary"; boundary.id = mid++;
        boundary.type   = visualization_msgs::msg::Marker::LINE_STRIP;
        boundary.action = visualization_msgs::msg::Marker::ADD;
        boundary.scale.x = 0.02;
        boundary.color.r = 1.0; boundary.color.g = 0.0; boundary.color.b = 0.0; boundary.color.a = 1.0f;
        boundary.pose.orientation.w = 1.0;
        for (auto [x, y] : std::initializer_list<std::pair<double,double>>{
                {0.23, 0.37}, {4.22, 0.37}, {4.22, 3.19}, {0.23, 3.19}, {0.23, 0.37}}) {
            geometry_msgs::msg::Point p;
            p.x = x; p.y = y; p.z = 0.0;
            boundary.points.push_back(p);
        }
        ma.markers.push_back(boundary);
    }

    // ── agent number labels ───────────────────────────────────────
    {
        auto stamp2 = get_clock()->now();
        for (int i = 1; i < dag_.n; i++) {
            if (!states_[i].valid) continue;
            visualization_msgs::msg::Marker m;
            m.header.frame_id = "world"; m.header.stamp = stamp2;
            m.ns = "agent_labels"; m.id = mid++;
            m.type   = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
            m.action = visualization_msgs::msg::Marker::ADD;
            m.pose.position.x = states_[i].pos.x();
            m.pose.position.y = states_[i].pos.y();
            m.pose.position.z = 0.25;
            m.pose.orientation.w = 1.0;
            m.scale.z = 0.15;
            auto [cr, cg, cb] = layer_color(dag_.depth[i]);
            m.color.r = cr; m.color.g = cg; m.color.b = cb; m.color.a = 1.0f;
            m.text = std::to_string(i);
            ma.markers.push_back(m);
        }
    }

    viz_pub_->publish(ma);
}

// ── CSV logging ──────────────────────────────────────────────

void FormationNode::log_csv(double now) {
    if (!csv_.is_open()) return;

    // average QP solve time across all real agents
    double qp_sum = 0.0;
    int qp_cnt = 0;
    for (int i = 1; i < dag_.n; i++) {
        if (states_[i].valid) { qp_sum += log_data_[i].qp_us; ++qp_cnt; }
    }
    double avg_qp_us = (qp_cnt > 0) ? qp_sum / qp_cnt : 0.0;

    csv_ << now << "," << mission_ << "," << avg_qp_us;
    for (int i = 1; i < dag_.n; i++) {
        if (states_[i].valid) {
            const auto& d = log_data_[i];
            csv_ << "," << states_[i].pos.x()
                 << "," << states_[i].pos.y()
                 << "," << states_[i].yaw
                 << "," << d.pos_err
                 << "," << d.vel_err
                 << "," << d.u_x
                 << "," << d.u_y;
        } else {
            csv_ << ",,,,,,,";
        }
    }
    csv_ << "\n";
    csv_.flush();
}
