#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <phasespace_msgs/msg/markers.hpp>
#include <Eigen/Dense>
#include <vector>
#include <deque>
#include <map>
#include <unordered_map>
#include <set>
#include <string>
#include <cmath>
#include <fstream>
#include <algorithm>
#include <functional>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <cstring>
#include <chrono>

// ═══════════════════════════════════════════════════════════════
// CONFIGURATION
// ═══════════════════════════════════════════════════════════════

struct AgentCfg {
    std::string ns;
    bool use_odom    = true;
    int marker_a     = -1;
    int marker_b     = -1;
    double radius    = 0.105;   // circumscribed radius of this robot [m]

    // Per-bot overrides — negative value means "use the global Config default"
    double max_v = -1.0;
    double max_w = -1.0;
    double k_p   = -1.0;
    double k_v   = -1.0;
};

struct Config {
    // topology
    int k            = 3;
    int n_l          = 2;

    // geometry
    double eta_0     = 0.950;  // leader ring radius η₀ (paper notation); η_s = η₀·αˢ
    double r_a_geo   = 0.30;    // r_a used for splay geometry / alpha calculation
    double cbf_margin = 0.05;   // surface-to-surface safety gap added on top of robot radii
    double leader_theta_offset = 0.0;  // global rotation of entire formation [rad]

    // Per-depth splay start angles [rad]. Index = depth (index 0 unused; index 1 = leaders, not applied).
    // depth 2: -2π/k makes birth=1 (2nd-born) face parent direction; birth=0 is 120° right, birth=2 is 120° left.
    //          Flip sign (+2π/k) to mirror: birth=0 left, birth=2 right.
    // depth 3+: 0.0 = first-born (birth=0) continues in parent direction (paper default)
    std::vector<double> layer_splay_start = {0.0, 0.0, -2.0*M_PI/3.0, 0.0};

    // control gains
    double k_p_base  = 2.0;
    double k_v_base  = 4.0;
    double ts_factor = 1.0;

    // CBF
    double gamma_cbf = 1.5;   
    double u_max     = 3.0;
    double cbf_near  = 1.05;   // multiplier of per-pair r_ij for emergency threshold
    double cbf_far   = 1.8;    // < η₁/r_ij=2.0: CBF inactive at steady-state formation distance

    // robot limits
    double max_v     = 0.02;   // slower for tighter formation
    double max_w     = 0.2;
    double v_min_reg = 0.01;
    double dead_band = 0.02;   // position error threshold below which robot stops [m]

    // timing
    double control_hz   = 100.0;
    double pose_timeout = 0.5;
    int vel_buf_size    = 50;
    int pos_buf_size    = 5;

    // logging
    // std::string csv_file = "/home/vedh/CF_RS/results/formation_log_3.csv";
    std::string csv_file = "/home/rbccps01/vedhas_CFRS/results/formation_log_2.csv";

    // UDP broadcast
    std::string udp_ip   = "192.168.0.100";
    int         udp_port = 5005;

    // agents — edit this list to change fleet size
    std::vector<AgentCfg> agents;
};

Config make_config() {
    Config c;
    c.k          = 3;
    c.n_l        = 2;
    c.eta_0               = 0.950;   // η₀: gives η₂=0.286m, 10% above r_ij=0.26m
    c.r_a_geo             = 0.26;
    c.leader_theta_offset = std::atan2(2.82, 3.99);  // arena diagonal: atan2(height, width)
    // depth 2: birth=1 (2nd-born) faces parent direction; birth=0 is 120° right; flip sign to mirror
    c.layer_splay_start = {0.0, 0.0, -2.0*M_PI/3.0, 0.0};
    // Two-agent diagonal-swap experiment.  The active controller is the
    // Python C3BF controller in c3bf_sim, which owns these cmd_vel topics.
    c.agents = {
        {"TB3_1", true},
        {"TB3_2", true},
    };

    // Legacy multi-agent mission roster retained for later experiments.
    // Do not enable these while running c3bf_sim/two_tb3.launch.py: that
    // launch deliberately spawns and controls exactly the two agents above.
    // {"HWTB3_5",  false,21,20},
    // {"HWTB3_3",  false,9,8},
    // {"TB3_3",  true}, {"TB3_4",  true}, {"TB3_5",  true},
    // {"limo2",  false, 18,19, 0.105, 0.01, 0.10, 0.5, 1.0},
    // {"TB3_6",  true}, {"HWTB3_10", false, 5,4}, {"TB3_7", true},
    // {"limo1",  false, 14,15, 0.105, 0.01, 0.10, 0.5, 1.0},
    // {"TB3_8", true}, {"TB3_9", true},
    return c;
}

// ═══════════════════════════════════════════════════════════════
// DATA STRUCTURES
// ═══════════════════════════════════════════════════════════════

struct AgentState {
    Eigen::Vector2d pos      = Eigen::Vector2d::Zero();
    Eigen::Vector2d vel      = Eigen::Vector2d::Zero();
    double yaw               = 0.0;
    double radius            = 0.105;
    bool valid               = false;
    double last_update       = 0.0;
    Eigen::Vector2d prev_pos = Eigen::Vector2d::Zero();
    double prev_time         = 0.0;
    bool has_prev            = false;
    std::deque<Eigen::Vector2d> vel_buf;
    std::deque<Eigen::Vector2d> pos_buf;
};

struct AgentLogData {
    double pos_err   = 0.0;
    double vel_err   = 0.0;
    double u_x       = 0.0;
    double u_y       = 0.0;
    double qp_us     = 0.0;   // QP solve time [µs]
};

struct LDAG {
    int n;
    int n_real;
    std::vector<int> parent;
    std::vector<int> depth;
    std::vector<double> splay_angle;
    std::vector<double> abs_theta;
    int max_depth;
    std::vector<int> leaders;
    std::vector<int> followers;
};

// ═══════════════════════════════════════════════════════════════
// LDAG CONSTRUCTION
// ═══════════════════════════════════════════════════════════════

LDAG build_ldag(int n_real, int k, int n_l,
                const std::vector<double>& layer_splay_start = {}) {
    int N = n_real + 1;

    std::vector<int> old_par(N, 0), old_dep(N, 0);
    int nxt = 1;
    for (int c = 0; c < n_l && nxt < N; c++, nxt++) {
        old_par[nxt] = 0;
        old_dep[nxt] = 1;
    }

    int cd = 1;
    while (nxt < N) {
        std::vector<int> at_lev;
        for (int i = 0; i < N; i++)
            if (old_dep[i] == cd) at_lev.push_back(i);

        std::set<int> gp_set;
        for (int i : at_lev) gp_set.insert(old_par[i]);
        std::vector<int> gps(gp_set.begin(), gp_set.end());

        // Interleaved BFS: for each child slot (child_rank), distribute one child
        // to each eligible parent across all grandparent families before giving
        // any parent its (child_rank+1)-th child.
        for (int child_rank = 0; child_rank < k && nxt < N; child_rank++) {
            for (int par_rank = 0; par_rank < k && nxt < N; par_rank++) {
                for (int gp : gps) {
                    std::vector<int> sibs;
                    for (int i : at_lev)
                        if (old_par[i] == gp) sibs.push_back(i);
                    if (par_rank < (int)sibs.size() && nxt < N) {
                        old_par[nxt] = sibs[par_rank];
                        old_dep[nxt] = cd + 1;
                        nxt++;
                    }
                }
            }
        }
        cd++;
    }

    // tree assignment
    std::vector<int> tree(N, 0);
    for (int i = 1; i < N; i++) {
        int c = i;
        while (old_dep[c] > 1) c = old_par[c];
        tree[i] = c;
    }

    // re-index: leaders first, then followers grouped by tree
    std::vector<int> n2o = {0};
    for (int l = 1; l <= n_l; l++) n2o.push_back(l);
    for (int lid = 1; lid <= n_l; lid++)
        for (int i = 1; i < N; i++)
            if (tree[i] == lid && i != lid) n2o.push_back(i);

    std::vector<int> o2n(N, 0);
    for (int nid = 0; nid < N; nid++) o2n[n2o[nid]] = nid;

    LDAG dag;
    dag.n = N;
    dag.n_real = n_real;
    dag.parent.resize(N, 0);
    dag.depth.resize(N, 0);
    dag.splay_angle.resize(N, 0.0);
    dag.abs_theta.resize(N, 0.0);
    dag.max_depth = 0;

    for (int oid = 1; oid < N; oid++) {
        int nid = o2n[oid];
        dag.parent[nid] = o2n[old_par[oid]];
        dag.depth[nid] = old_dep[oid];
        dag.max_depth = std::max(dag.max_depth, dag.depth[nid]);
    }

    // splay angles by birth order among siblings
    // depth 1 (leaders): no layer_splay_start offset — convention unchanged
    // depth 2+: optional per-layer start offset rotates the birth-0 position
    for (int i = 1; i < N; i++) {
        int p = dag.parent[i];
        std::vector<int> sibs;
        for (int j = 1; j < N; j++)
            if (dag.parent[j] == p) sibs.push_back(j);
        int birth  = (int)(std::find(sibs.begin(), sibs.end(), i) - sibs.begin());
        int n_sibs = (dag.depth[i] == 1) ? n_l : k;
        double start = 0.0;
        if (dag.depth[i] > 1 && dag.depth[i] < (int)layer_splay_start.size())
            start = layer_splay_start[dag.depth[i]];
        dag.splay_angle[i] = start + birth * (2.0 * M_PI / n_sibs);
    }

    // absolute theta: recursive sum from root
    for (int d = 1; d <= dag.max_depth; d++)
        for (int i = 1; i < N; i++)
            if (dag.depth[i] == d)
                dag.abs_theta[i] = dag.abs_theta[dag.parent[i]] + dag.splay_angle[i];

    for (int i = 1; i < N; i++) {
        if (dag.depth[i] == 1) dag.leaders.push_back(i);
        else dag.followers.push_back(i);
    }
    return dag;
}

// ═══════════════════════════════════════════════════════════════
// MATH — PURE FUNCTIONS
// ═══════════════════════════════════════════════════════════════

// Implements paper Lemma (Geometric Safety Constraints):
//   C1-C3: η_{s-1} > max{r_a, r_a/(2sinπ/k), r_a/(2(sinπ/k / α - 1))}  ∀s∈[1,d]
//   C4:    η₀ > r_a / (2(sinπ/n_l - α_c)),  α_c = (α - α^d)/(1-α)
// Returns the maximum feasible α (same choice as paper example).
double compute_alpha(double eta_0, double r_a, int k, int n_l, int d) {
    const double sin_k  = std::sin(M_PI / k);
    const double sin_nl = std::sin(M_PI / n_l);
    for (double a = 0.990; a > 0.001; a -= 0.001) {
        bool ok = true;
        for (int s = 1; s <= d && ok; s++) {
            double eta = eta_0 * std::pow(a, s - 1);
            if (eta <= r_a)                        { ok = false; break; }   // C1
            if (eta * 2.0 * sin_k <= r_a)          { ok = false; break; }   // C2
            if (a >= sin_k)                         { ok = false; break; }   // C3 denom guard
            if (eta * 2.0 * (sin_k / a - 1.0) <= r_a) { ok = false; break; } // C3
        }
        if (ok) {
            double alpha_c = (a - std::pow(a, d)) / (1.0 - a);             // C4
            double denom   = 2.0 * (sin_nl - alpha_c);
            if (denom <= 0.0 || eta_0 <= r_a / denom) ok = false;
        }
        if (ok) return a;
    }
    return 0.0;
}

// 2D active-set QP:  min ||u - u_ref||^2  s.t.  A u <= b
Eigen::Vector2d solve_qp_2d(const Eigen::Vector2d& u_ref,
                             const Eigen::MatrixXd& A,
                             const Eigen::VectorXd& b) {
    int m = (int)A.rows();
    if (m == 0) return u_ref;

    auto ok = [&](const Eigen::Vector2d& u) {
        for (int i = 0; i < m; i++)
            if (A.row(i).dot(u) > b(i) + 1e-6) return false;
        return true;
    };

    if (ok(u_ref)) return u_ref;

    Eigen::Vector2d best = Eigen::Vector2d::Zero();
    double best_c = 1e18;
    bool found = false;

    auto try_pt = [&](const Eigen::Vector2d& u) {
        if (!ok(u)) return;
        double c = (u - u_ref).squaredNorm();
        if (c < best_c) { best = u; best_c = c; found = true; }
    };

    // one active constraint: project u_ref onto boundary
    for (int i = 0; i < m; i++) {
        Eigen::Vector2d a = A.row(i);
        double a2 = a.squaredNorm();
        if (a2 < 1e-12) continue;
        try_pt(u_ref - ((a.dot(u_ref) - b(i)) / a2) * a);
    }

    // two active constraints: intersection vertex
    for (int i = 0; i < m; i++) {
        for (int j = i + 1; j < m; j++) {
            Eigen::Matrix2d M;
            M.row(0) = A.row(i);
            M.row(1) = A.row(j);
            if (std::abs(M.determinant()) < 1e-12) continue;
            try_pt(M.inverse() * Eigen::Vector2d(b(i), b(j)));
        }
    }

    return found ? best : Eigen::Vector2d::Zero();
}

Eigen::Vector2d c3bf_filter(const Eigen::Vector2d& u_ref, int idx,
                            const std::vector<AgentState>& st,
                            const LDAG& dag, const Config& cfg) {
    std::vector<Eigen::RowVector2d> G_rows;
    std::vector<double> h_vals;

    for (int j = 1; j < dag.n; j++) {
        if (j == idx || !st[j].valid) continue;

        double r_ij = st[idx].radius + st[j].radius + cfg.cbf_margin;

        Eigen::Vector2d p = st[j].pos - st[idx].pos;
        double pn = p.norm();
        if (pn > r_ij * cfg.cbf_far) continue;
        if (pn <= r_ij * cfg.cbf_near)
            return -(p / (pn + 1e-8)) * cfg.u_max;

        Eigen::Vector2d vr = st[j].vel - st[idx].vel;
        double vn = vr.norm();
        if (vn < 1e-6) continue;

        double sq = std::sqrt(std::max(0.0, pn * pn - r_ij * r_ij));
        double h  = p.dot(vr) + vn * sq;

        G_rows.push_back((p + vr * (sq / vn)).transpose());
        h_vals.push_back(vn * vn + vn * p.dot(vr) / sq + cfg.gamma_cbf * h);
    }

    if (G_rows.empty()) return u_ref;

    int m = (int)G_rows.size();
    Eigen::MatrixXd A(m, 2);
    Eigen::VectorXd b(m);
    for (int i = 0; i < m; i++) { A.row(i) = G_rows[i]; b(i) = h_vals[i]; }

    return solve_qp_2d(u_ref, A, b);
}

std::pair<double, double> accel_to_cmd(const Eigen::Vector2d& u, double yaw,
                                       double speed, double dt,
                                       double max_v, double max_w, double v_min_reg) {
    double cs = std::cos(yaw), sn = std::sin(yaw);
    double a_fwd = u.x() * cs + u.y() * sn;
    double a_lat = -u.x() * sn + u.y() * cs;
    double v_cmd = std::clamp(speed + a_fwd * dt, -max_v, max_v);
    double w_cmd = std::clamp(a_lat / std::max(speed, v_min_reg), -max_w, max_w);
    return {v_cmd, w_cmd};
}

class FormationNode : public rclcpp::Node {
public:
    FormationNode(const Config& cfg)
        : Node("formation_node"), cfg_(cfg)
    {
        n_real_ = (int)cfg_.agents.size();
        dag_    = build_ldag(n_real_, cfg_.k, cfg_.n_l, cfg_.layer_splay_start);
        alpha_  = compute_alpha(cfg_.eta_0, cfg_.r_a_geo, cfg_.k, cfg_.n_l, dag_.max_depth);
        dt_     = 1.0 / cfg_.control_hz;

        states_.resize(dag_.n);
        log_data_.resize(dag_.n);
        states_[0].pos   = {2.225, 1.78};   // arena centre
        states_[0].valid = true;

        RCLCPP_INFO(get_logger(),
            "LDAG: n=%d k=%d n_l=%d depth=%d alpha=%.4f | leaders=%zu followers=%zu",
            n_real_, cfg_.k, cfg_.n_l, dag_.max_depth, alpha_,
            dag_.leaders.size(), dag_.followers.size());

        // per-layer geometry debug
        RCLCPP_INFO(get_logger(), "--- Layer geometry check (r_a_geo=%.3f, cbf_margin=%.3f, k=%d) ---",
            cfg_.r_a_geo, cfg_.cbf_margin, cfg_.k);
        for (int d = 1; d <= dag_.max_depth; d++) {
            double eta_s       = cfg_.eta_0 * std::pow(alpha_, d - 1);
            double min_sibling = 2.0 * eta_s * std::sin(M_PI / cfg_.k);
            double cbf_active  = cfg_.cbf_near * cfg_.r_a_geo;
            bool col_parent    = eta_s < cfg_.r_a_geo;
            bool col_sibling   = min_sibling < cfg_.r_a_geo;
            bool cbf_parent    = eta_s < cbf_active;
            bool cbf_sibling   = min_sibling < cbf_active;
            RCLCPP_INFO(get_logger(),
                "  depth %d: eta=%.4f  min_sib=%.4f | "
                "collision: parent=%s sib=%s | CBF-active: parent=%s sib=%s",
                d, eta_s, min_sibling,
                col_parent  ? "YES" : "ok",
                col_sibling ? "YES" : "ok",
                cbf_parent  ? "WARN" : "ok",
                cbf_sibling ? "WARN" : "ok");
        }
        RCLCPP_INFO(get_logger(), "--- end layer check ---");

        for (int i = 0; i < n_real_; i++) {
            int id = i + 1;
            const auto& ac = cfg_.agents[i];

            states_[id].radius = ac.radius;

            cmd_pubs_[id] = create_publisher<geometry_msgs::msg::Twist>(
                "/" + ac.ns + "/cmd_vel", 10);

            if (ac.use_odom) {
                odom_subs_.push_back(create_subscription<nav_msgs::msg::Odometry>(
                    "/" + ac.ns + "/odom", 10,
                    [this, id](nav_msgs::msg::Odometry::SharedPtr m) { odom_cb(m, id); }));
            } else if (ac.marker_a >= 0 && ac.marker_b >= 0) {
                agent_marker_pairs_[id] = {ac.marker_a, ac.marker_b};
            } else {
                pose_subs_.push_back(create_subscription<geometry_msgs::msg::PoseStamped>(
                    "/" + ac.ns + "/pose", 10,
                    [this, id](geometry_msgs::msg::PoseStamped::SharedPtr m) { pose_cb(m, id); }));
            }
        }

        if (!agent_marker_pairs_.empty()) {
            mocap_sub_ = create_subscription<phasespace_msgs::msg::Markers>(
                "/phasespace/markers", rclcpp::SensorDataQoS(),
                [this](phasespace_msgs::msg::Markers::SharedPtr m) { mocap_cb(m); });
            RCLCPP_INFO(get_logger(), "MOCAP: subscribed to /phasespace/markers for %zu agents",
                agent_marker_pairs_.size());
        }

        viz_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/formation/viz", 10);

        if (!cfg_.csv_file.empty()) {
            csv_.open(cfg_.csv_file);
            if (!csv_.is_open()) {
                RCLCPP_ERROR(get_logger(), "CSV: FAILED to open '%s' — check the directory exists!",
                    cfg_.csv_file.c_str());
            } else {
                RCLCPP_INFO(get_logger(), "CSV: logging to '%s'", cfg_.csv_file.c_str());
                csv_ << "time,state,avg_qp_us";
                for (int i = 1; i < dag_.n; i++)
                    csv_ << ",x" << i << ",y" << i << ",yaw" << i
                         << ",pos_err" << i << ",vel_err" << i
                         << ",u_x" << i << ",u_y" << i;
                csv_ << "\n";
            }
        }

        timer_ = rclcpp::create_timer(
            this,
            this->get_clock(),
            rclcpp::Duration::from_seconds(1.0 / cfg_.control_hz),
            std::bind(&FormationNode::control_loop, this));

        mission_ = "LDAG_VIZ";

        // init UDP broadcast socket (receiver.py listens on port 5005)
        udp_sock_ = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (udp_sock_ >= 0) {
            int bcast = 1;
            setsockopt(udp_sock_, SOL_SOCKET, SO_BROADCAST, &bcast, sizeof(bcast));
            memset(&udp_bcast_addr_, 0, sizeof(udp_bcast_addr_));
            udp_bcast_addr_.sin_family      = AF_INET;
            udp_bcast_addr_.sin_port        = htons(cfg_.udp_port);
            inet_pton(AF_INET, cfg_.udp_ip.c_str(), &udp_bcast_addr_.sin_addr);
        }
    }

private:
    Config cfg_;
    int n_real_;
    double alpha_, dt_;
    double last_loop_t_       = 0.0;
    double ldag_viz_t_        = -1.0;
    double rigidity_viz_t_    = -1.0;
    int    splay_settled_cnt_ = 0;     // consecutive cycles all agents within dead_band
    LDAG dag_;
    std::vector<AgentState> states_;
    std::vector<AgentLogData> log_data_;   // per-agent, updated each control tick
    std::string mission_;

    // UDP broadcast to projector PC
    int udp_sock_ = -1;
    struct sockaddr_in udp_bcast_addr_;
    double last_udp_t_ = 0.0;

    std::map<int, rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr> cmd_pubs_;
    std::vector<rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr> odom_subs_;
    std::vector<rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr> pose_subs_;
    rclcpp::Subscription<phasespace_msgs::msg::Markers>::SharedPtr mocap_sub_;
    std::map<int, std::pair<int,int>> agent_marker_pairs_;   // agent_id → (marker_a_id, marker_b_id)
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr viz_pub_;
    rclcpp::TimerBase::SharedPtr timer_;
    std::ofstream csv_;

    // ── utility (implemented in mission_utility.cpp) ─────────
    void publish_viz();
    void publish_ldag_viz();
    void publish_rigidity_viz();
    void log_csv(double now);
    void broadcast_udp();
    double ldag_sensing_range(int i) const;
    Eigen::Vector2d ldag_splay_pos(int i) const;

    // ── per-bot effective limits/gains (fall back to global if not overridden) ─

    double eff_max_v(int id) const {
        double v = cfg_.agents[id - 1].max_v;
        return v >= 0.0 ? v : cfg_.max_v;
    }
    double eff_max_w(int id) const {
        double w = cfg_.agents[id - 1].max_w;
        return w >= 0.0 ? w : cfg_.max_w;
    }
    double eff_k_p(int id) const {
        double k = cfg_.agents[id - 1].k_p;
        return k >= 0.0 ? k : cfg_.k_p_base;
    }
    double eff_k_v(int id) const {
        double k = cfg_.agents[id - 1].k_v;
        return k >= 0.0 ? k : cfg_.k_v_base;
    }

    // ── helpers ──────────────────────────────────────────────

    double now_sec() { return get_clock()->now().seconds(); }

    static double quat_to_yaw(double qx, double qy, double qz, double qw) {
        return std::atan2(2.0 * (qw * qz + qx * qy),
                          1.0 - 2.0 * (qy * qy + qz * qz));
    }

    void update_velocity(int id) {
        auto& s = states_[id];
        if (!s.valid) return;
        double now = now_sec();
        if (!s.has_prev) {
            s.prev_pos = s.pos; s.prev_time = now; s.has_prev = true;
            return;
        }
        double elapsed = now - s.prev_time;
        if (elapsed < 1e-4 || elapsed > 1.0) {
            s.prev_pos = s.pos; s.prev_time = now;
            return;
        }
        s.vel_buf.push_back((s.pos - s.prev_pos) / elapsed);
        while ((int)s.vel_buf.size() > cfg_.vel_buf_size) s.vel_buf.pop_front();

        Eigen::Vector2d sum = Eigen::Vector2d::Zero();
        for (auto& v : s.vel_buf) sum += v;
        s.vel = sum / (double)s.vel_buf.size();

        s.prev_pos = s.pos;
        s.prev_time = now;
    }

    // ── callbacks ───────────────────────────────────────────

    void odom_cb(nav_msgs::msg::Odometry::SharedPtr m, int id) {
        auto& s = states_[id];
        s.pos = {m->pose.pose.position.x, m->pose.pose.position.y};
        auto& q = m->pose.pose.orientation;
        s.yaw = quat_to_yaw(q.x, q.y, q.z, q.w);
        double v_body = m->twist.twist.linear.x;
        s.vel = {v_body * std::cos(s.yaw), v_body * std::sin(s.yaw)};
        s.valid = true;
        s.last_update = now_sec();
    }

    void pose_cb(geometry_msgs::msg::PoseStamped::SharedPtr m, int id) {
        auto& s = states_[id];
        s.pos = {m->pose.position.x, m->pose.position.y};
        auto& q = m->pose.orientation;
        s.yaw = quat_to_yaw(q.x, q.y, q.z, q.w);
        s.valid = true;
        s.last_update = now_sec();
        update_velocity(id);
    }

    void mocap_cb(phasespace_msgs::msg::Markers::SharedPtr msg) {
        // build id→marker lookup
        std::unordered_map<uint32_t, const phasespace_msgs::msg::Marker*> id_map;
        id_map.reserve(msg->markers.size());
        for (auto& mk : msg->markers)
            id_map[mk.id] = &mk;

        for (auto& [agent_id, pair] : agent_marker_pairs_) {
            auto it_a = id_map.find(static_cast<uint32_t>(pair.first));
            auto it_b = id_map.find(static_cast<uint32_t>(pair.second));
            if (it_a == id_map.end() || it_b == id_map.end()) continue;

            const auto& ma = *it_a->second;
            const auto& mb = *it_b->second;

            // raw midpoint from the two markers
            Eigen::Vector2d raw((ma.x + mb.x) / 2.0, (ma.y + mb.y) / 2.0);

            auto& s = states_[agent_id];
            s.pos_buf.push_back(raw);
            while ((int)s.pos_buf.size() > cfg_.pos_buf_size) s.pos_buf.pop_front();

            // averaged position over the buffer window
            Eigen::Vector2d avg = Eigen::Vector2d::Zero();
            for (auto& p : s.pos_buf) avg += p;
            avg /= static_cast<double>(s.pos_buf.size());

            s.pos = avg;
            s.yaw = std::atan2(mb.y - ma.y, mb.x - ma.x);
            s.valid = true;
            s.last_update = now_sec();
            update_velocity(agent_id);
        }
    }

    void publish_cmd(int id, double v, double w) {
        geometry_msgs::msg::Twist t;
        t.linear.x = v; t.angular.z = w;
        cmd_pubs_[id]->publish(t);
    }

    // ── control ─────────────────────────────────────────────

    void control_loop() {
        double now = now_sec();
        double dt  = (last_loop_t_ > 0.0) ? (now - last_loop_t_) : dt_;
        last_loop_t_ = now;

        if (mission_ == "SPLAY") {
            for (int lid : dag_.leaders) {
                if (!states_[lid].valid) continue;
                if (now - states_[lid].last_update > cfg_.pose_timeout) continue;

                double gain_r = std::pow(cfg_.ts_factor, dag_.depth[lid] - 1);
                double kp = eff_k_p(lid) * gain_r;
                double kv = eff_k_v(lid) * gain_r;

                double eta_s = cfg_.eta_0 * std::pow(alpha_, dag_.depth[lid] - 1);
                double phi   = dag_.abs_theta[lid] + cfg_.leader_theta_offset;
                Eigen::Vector2d offset(eta_s * std::cos(phi), eta_s * std::sin(phi));

                Eigen::Vector2d pos_err_l = states_[0].pos + offset - states_[lid].pos;
                if (pos_err_l.norm() < cfg_.dead_band) {
                    publish_cmd(lid, 0.0, 0.0);
                    log_data_[lid] = {};
                    continue;
                }

                Eigen::Vector2d vel_err_l = states_[0].vel - states_[lid].vel;
                Eigen::Vector2d u_nom = kp * pos_err_l + kv * vel_err_l;

                auto t0_qp = std::chrono::steady_clock::now();
                Eigen::Vector2d u_safe = c3bf_filter(u_nom, lid, states_, dag_, cfg_);
                double qp_us_l = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0_qp).count();

                log_data_[lid] = {pos_err_l.norm(), vel_err_l.norm(),
                                  u_safe.x(), u_safe.y(), qp_us_l};

                auto [vc, wc] = accel_to_cmd(u_safe, states_[lid].yaw,
                                            states_[lid].vel.norm(), dt,
                                            eff_max_v(lid), eff_max_w(lid), cfg_.v_min_reg);
                publish_cmd(lid, vc, wc);
            }

            for (int fid : dag_.followers) {
                if (!states_[fid].valid) continue;
                if (now - states_[fid].last_update > cfg_.pose_timeout) continue;

                int p = dag_.parent[fid];
                if (!states_[p].valid) continue;

                double gain_r = std::pow(cfg_.ts_factor, dag_.depth[fid] - 1);
                double kp = eff_k_p(fid) * gain_r;
                double kv = eff_k_v(fid) * gain_r;

                double eta_s = cfg_.eta_0 * std::pow(alpha_, dag_.depth[fid] - 1);
                double phi   = dag_.abs_theta[fid] + cfg_.leader_theta_offset;
                Eigen::Vector2d offset(eta_s * std::cos(phi), eta_s * std::sin(phi));

                Eigen::Vector2d pos_err_f = states_[p].pos + offset - states_[fid].pos;
                if (pos_err_f.norm() < cfg_.dead_band) {
                    publish_cmd(fid, 0.0, 0.0);
                    log_data_[fid] = {};
                    continue;
                }

                Eigen::Vector2d vel_err_f = states_[p].vel - states_[fid].vel;
                Eigen::Vector2d u_nom = kp * pos_err_f + kv * vel_err_f;

                auto t0_qp = std::chrono::steady_clock::now();
                Eigen::Vector2d u_safe = c3bf_filter(u_nom, fid, states_, dag_, cfg_);
                double qp_us_f = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0_qp).count();

                log_data_[fid] = {pos_err_f.norm(), vel_err_f.norm(),
                                  u_safe.x(), u_safe.y(), qp_us_f};

                auto [vc, wc] = accel_to_cmd(u_safe, states_[fid].yaw,
                                             states_[fid].vel.norm(), dt,
                                             eff_max_v(fid), eff_max_w(fid), cfg_.v_min_reg);
                publish_cmd(fid, vc, wc);
            }

            // convergence check — switch to RIGIDITY_VIZ once settled
            // settle_tol is deliberately looser than dead_band (motion stop threshold)
            // to account for CBF steady-state offsets and centroid drift
            constexpr double settle_tol = 0.187;  // generous — accounts for CBF steady-state offset
            bool settled = true;
            int  worst_id  = -1;
            double worst_err = 0.0;
            for (int lid : dag_.leaders) {
                if (!states_[lid].valid) { settled = false; worst_id = lid; worst_err = 99.0; break; }
                double eta_s = cfg_.eta_0 * std::pow(alpha_, dag_.depth[lid] - 1);
                double phi   = dag_.abs_theta[lid] + cfg_.leader_theta_offset;
                Eigen::Vector2d off(eta_s * std::cos(phi), eta_s * std::sin(phi));
                double err = (states_[0].pos + off - states_[lid].pos).norm();
                if (err > worst_err) { worst_err = err; worst_id = lid; }
                if (err >= settle_tol) { settled = false; }
            }
            for (int fid : dag_.followers) {
                int p = dag_.parent[fid];
                if (!states_[fid].valid || !states_[p].valid) { settled = false; worst_id = fid; worst_err = 99.0; continue; }
                double eta_s = cfg_.eta_0 * std::pow(alpha_, dag_.depth[fid] - 1);
                double phi   = dag_.abs_theta[fid] + cfg_.leader_theta_offset;
                Eigen::Vector2d off(eta_s * std::cos(phi), eta_s * std::sin(phi));
                double err = (states_[p].pos + off - states_[fid].pos).norm();
                if (err > worst_err) { worst_err = err; worst_id = fid; }
                if (err >= settle_tol) settled = false;
            }
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
                "SPLAY settle: cnt=%d  worst=agent%d err=%.3fm (tol=%.2fm)",
                splay_settled_cnt_, worst_id, worst_err, settle_tol);
            splay_settled_cnt_ = settled ? splay_settled_cnt_ + 1 : 0;
            if (splay_settled_cnt_ >= 200) {  // ~2 s at 100 Hz
                RCLCPP_INFO(get_logger(), "Formation settled — switching to RIGIDITY_VIZ");
                mission_ = "RIGIDITY_VIZ";
                splay_settled_cnt_ = 0;
            }
        }

        if (mission_ == "LDAG_VIZ") {
            for (int i = 1; i < dag_.n; i++)
                if (cmd_pubs_.count(i)) publish_cmd(i, 0.0, 0.0);
            publish_ldag_viz();
            log_csv(now);
            broadcast_udp();
            return;
        }

        if (mission_ == "RIGIDITY_VIZ") {
            for (int i = 1; i < dag_.n; i++)
                if (cmd_pubs_.count(i)) publish_cmd(i, 0.0, 0.0);
            publish_rigidity_viz();
            log_csv(now);
            broadcast_udp();
            return;
        }

        publish_viz();
        log_csv(now);
        broadcast_udp();
    }

};

#include "mission_utility.cpp"

// ═══════════════════════════════════════════════════════════════
// MAIN
// ═══════════════════════════════════════════════════════════════

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<FormationNode>(make_config()));
    rclcpp::shutdown();
    return 0;
}
