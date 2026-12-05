#include "search_mobile.h"

#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <unordered_set>

namespace {

constexpr int kPolicySize = 7000;
constexpr int kInputPlanes = 139;
constexpr int kPlaneElems = 80;
constexpr int kTensorSize = kInputPlanes * kPlaneElems;
constexpr double kFpuReduction = 0.25;
constexpr int kVirtualLoss = 3;
constexpr int kMaxSelectDepth = 160;
constexpr int kPvDepth = 8;
constexpr size_t kTtMaxNodes = 250000;

#pragma pack(push, 1)
struct DiskPos {
    uint64_t key;
    uint32_t offset;
    uint16_t count;
    uint16_t reserved;
};
struct DiskMove {
    uint32_t move;
    uint32_t w;
    uint32_t d;
    uint32_t l;
};
#pragma pack(pop)

static_assert(sizeof(DiskPos) == 16, "DiskPos size");
static_assert(sizeof(DiskMove) == 16, "DiskMove size");

bool pread_exact(int fd, void* dst, size_t n, int64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::pread(fd, p + got, n - got, static_cast<off_t>(off + static_cast<int64_t>(got)));
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

double terminal_value(Engine& sim) {
    float r = sim.result();
    return sim.side() == 0 ? r : -r;
}

}  // namespace

BookReader::~BookReader() { close(); }

bool BookReader::open_fd(int dup_fd, int64_t offset, int64_t length) {
    close();
    if (dup_fd < 0 || length < 16) return false;
    uint8_t hdr[16];
    if (!pread_exact(dup_fd, hdr, 16, offset)) {
        ::close(dup_fd);
        return false;
    }
    if (std::memcmp(hdr, "CBBOOK01", 8) != 0) {
        ::close(dup_fd);
        return false;
    }
    uint32_t np = 0, nm = 0;
    std::memcpy(&np, hdr + 8, 4);
    std::memcpy(&nm, hdr + 12, 4);
    int64_t need = 16 + static_cast<int64_t>(np) * 16 + static_cast<int64_t>(nm) * 16;
    if (need > length) {
        ::close(dup_fd);
        return false;
    }
    fd_ = dup_fd;
    base_offset_ = offset;
    total_len_ = length;
    num_positions_ = np;
    num_moves_ = nm;
    return true;
}

void BookReader::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    num_positions_ = 0;
    num_moves_ = 0;
}

std::vector<BookMoveStat> BookReader::lookup(uint64_t key) const {
    std::vector<BookMoveStat> out;
    if (fd_ < 0 || num_positions_ == 0) return out;
    const int64_t pos_base = base_offset_ + 16;
    uint32_t lo = 0, hi = num_positions_;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        DiskPos dp{};
        if (!pread_exact(fd_, &dp, sizeof(dp), pos_base + static_cast<int64_t>(mid) * 16))
            return out;
        if (dp.key < key) {
            lo = mid + 1;
        } else if (dp.key > key) {
            hi = mid;
        } else {
            if (dp.count == 0 || dp.offset + dp.count > num_moves_) return out;
            std::vector<DiskMove> raw(dp.count);
            int64_t mv_base = pos_base + static_cast<int64_t>(num_positions_) * 16 +
                              static_cast<int64_t>(dp.offset) * 16;
            if (!pread_exact(fd_, raw.data(), raw.size() * sizeof(DiskMove), mv_base))
                return out;
            out.reserve(raw.size());
            for (const auto& r : raw) {
                out.push_back(BookMoveStat{r.move, r.w, r.d, r.l});
            }
            return out;
        }
    }
    return out;
}

std::vector<TrapLine> BookReader::find_traps(const std::string& start_fen, uint32_t min_games,
                                             double min_win_pct, int max_depth,
                                             int max_results) const {
    std::vector<TrapLine> out;
    if (fd_ < 0 || num_positions_ == 0) return out;

    struct QueueItem {
        std::vector<uint32_t> prefix;
        uint64_t hash = 0;
    };
    Engine root = start_fen.empty() ? Engine() : Engine::from_fen(start_fen);
    if (!root.valid()) return out;

    std::vector<QueueItem> queue;
    queue.push_back(QueueItem{{}, root.hash()});
    std::unordered_set<uint64_t> visited;
    visited.insert(root.hash());

    size_t head = 0;
    constexpr size_t kMaxVisited = 2800;
    while (head < queue.size() && visited.size() < kMaxVisited) {
        const QueueItem cur = queue[head++];
        const int depth = static_cast<int>(cur.prefix.size());
        auto mvs = lookup(cur.hash);
        if (mvs.empty()) continue;

        uint64_t pos_total = 0;
        for (const auto& bm : mvs) pos_total += uint64_t(bm.w) + bm.d + bm.l;

        // Detect whether a popular move here scores poorly (a tempting blunder / trap bait)
        bool has_bait = false;
        for (const auto& bm : mvs) {
            uint64_t n = uint64_t(bm.w) + bm.d + bm.l;
            if (n * 5 >= pos_total && n >= min_games) {
                double wp = (bm.w + 0.5 * bm.d) * 100.0 / n;
                if (wp <= 42.0) has_bait = true;
            }
        }

        if (depth >= 2) {
            for (const auto& bm : mvs) {
                uint32_t n = bm.w + bm.d + bm.l;
                if (n < min_games) continue;
                double wp = (bm.w + 0.5 * bm.d) * 100.0 / n;
                if (wp >= min_win_pct) {
                    double sc = (wp - 50.0) * std::log1p(double(n)) * (has_bait ? 1.35 : 1.0);
                    out.push_back(TrapLine{cur.prefix, bm.move, bm.w, bm.d, bm.l, sc, has_bait});
                }
            }
        }

        if (depth >= max_depth) continue;
        Engine base = Engine::from_moves(cur.prefix, start_fen);
        if (!base.valid()) continue;

        int expanded_branches = 0;
        for (const auto& bm : mvs) {
            if (expanded_branches >= 5) break;
            uint32_t n = bm.w + bm.d + bm.l;
            if (n < min_games) continue;
            Engine next_e = base;
            if (!next_e.move(bm.move)) continue;
            uint64_t nh = next_e.hash();
            ++expanded_branches;
            if (visited.insert(nh).second) {
                auto np = cur.prefix;
                np.push_back(bm.move);
                queue.push_back(QueueItem{std::move(np), nh});
            }
        }
    }

    std::sort(out.begin(), out.end(), [](const TrapLine& a, const TrapLine& b) {
        return a.score > b.score;
    });
    std::unordered_set<uint64_t> seen_moves;
    std::vector<TrapLine> dedup;
    for (auto& t : out) {
        uint64_t sig = (uint64_t(t.trap_move) << 32) ^ uint64_t(t.prefix.size() > 0 ? t.prefix.back() : 0);
        if (seen_moves.insert(sig).second) {
            dedup.push_back(std::move(t));
            if (static_cast<int>(dedup.size()) >= max_results) break;
        }
    }
    return dedup;
}

Node* MctsTree::get(uint64_t hash) {
    auto it = map_.find(hash);
    if (it != map_.end()) return it->second;
    arena_.emplace_back();
    Node* n = &arena_.back();
    map_[hash] = n;
    return n;
}

Node* MctsTree::find(uint64_t hash) const {
    auto it = map_.find(hash);
    return it == map_.end() ? nullptr : it->second;
}

void MctsTree::clear() {
    map_.clear();
    arena_.clear();
}

void MctsTree::prune(uint64_t root_hash) {
    if (map_.size() <= kTtMaxNodes) return;
    Node* root = find(root_hash);
    if (!root) {
        clear();
        return;
    }
    std::unordered_map<const Node*, Node*> remap;
    std::deque<Node> next_arena;
    std::unordered_map<uint64_t, Node*> next_map;

    auto clone_shell = [&](uint64_t h, const Node* src) -> Node* {
        auto it = remap.find(src);
        if (it != remap.end()) return it->second;
        next_arena.emplace_back();
        Node* dst = &next_arena.back();
        dst->visits = src->visits;
        dst->vloss = 0;
        dst->value_sum = src->value_sum;
        dst->draw_sum = src->draw_sum;
        dst->expanded = src->expanded;
        dst->terminal = src->terminal;
        dst->lower = src->lower;
        dst->upper = src->upper;
        dst->children = src->children;
        remap[src] = dst;
        next_map[h] = dst;
        return dst;
    };

    clone_shell(root_hash, root);
    std::vector<Node*> to_fix{next_map[root_hash]};
    while (!to_fix.empty()) {
        Node* cur = to_fix.back();
        to_fix.pop_back();
        for (Edge& e : cur->children) {
            if (!e.child) continue;
            auto it = remap.find(e.child);
            if (it == remap.end()) {
                Node* cloned = clone_shell(e.hash, e.child);
                e.child = cloned;
                to_fix.push_back(cloned);
            } else {
                e.child = it->second;
            }
        }
    }
    map_.swap(next_map);
    arena_.swap(next_arena);
}

namespace {

SearchSnapshot collect_snapshot(const Node* root, const Engine& root_engine, int stm,
                                int reused, int merges, bool finished) {
    SearchSnapshot res;
    res.stm = stm;
    res.sims = root->visits;
    res.root_q = root->q();
    res.root_d = root->visits ? root->draw_sum / root->visits : 0.0;
    res.finished = finished;
    res.reused = reused;
    res.merges = merges;

    double total_visits = 0.0;
    for (const auto& e : root->children) total_visits += e.child->visits;

    for (const auto& e : root->children) {
        const Node* c = e.child;
        int n = c->visits;
        if (n == 0) continue;
        MoveStat s;
        s.move = e.move;
        s.visits = n;
        s.frac = total_visits > 0.0 ? n / total_visits : 0.0;
        s.prior = e.prior;
        s.q = -(c->value_sum / n);
        s.d = std::min(1.0, std::max(0.0, c->draw_sum / n));
        s.w = std::max(0.0, (1.0 - s.d + s.q) / 2.0);
        s.l = std::max(0.0, (1.0 - s.d - s.q) / 2.0);
        s.mate = (c->upper == -1) || (c->terminal && c->value_sum <= -n + 1e-6);

        std::vector<uint32_t> pv{e.move};
        Engine sim = root_engine;
        sim.move(e.move);
        std::unordered_set<uint64_t> seen;
        const Node* node = c;
        for (int d = 0; d < kPvDepth; ++d) {
            if (node->terminal || !node->expanded || node->children.empty()) break;
            const Edge* best = nullptr;
            for (const auto& ce : node->children) {
                if (ce.child->visits > 0 && (!best || ce.child->visits > best->child->visits))
                    best = &ce;
            }
            if (!best) break;
            pv.push_back(best->move);
            if (!sim.move(best->move)) break;
            if (seen.count(best->hash)) break;
            seen.insert(best->hash);
            node = best->child;
        }
        s.pv_moves = pv;

        Engine mark_engine = root_engine;
        std::string text;
        for (size_t k = 0; k < pv.size(); ++k) {
            if (!mark_engine.move(pv[k])) break;
            if (k) text += ' ';
            text += move_uci(pv[k]);
            bool mate = mark_engine.is_over() && std::abs(mark_engine.result()) > 0.5f;
            std::string mark;
            if (mate) mark = "#";
            else if (mark_engine.is_check()) mark = "+";
            if (k == 0) s.move_mark = mark;
            text += mark;
            if (mate) break;
        }
        s.pv_text = std::move(text);
        res.moves.push_back(std::move(s));
    }

    std::sort(res.moves.begin(), res.moves.end(), [](const MoveStat& a, const MoveStat& b) {
        if (a.mate != b.mate) return a.mate;
        return a.visits > b.visits;
    });
    return res;
}

}  // namespace

SearchSnapshot run_mcts_search(
    MctsTree& tree,
    const std::vector<uint32_t>& history,
    const std::string& start_fen,
    int max_sims,
    int batch_size,
    double cpuct,
    double contempt,
    const std::atomic<bool>& stop_flag,
    const InferCallback& infer_fn,
    const ProgressCallback& progress_fn) {
    Engine root_engine = Engine::from_moves(history, start_fen);
    if (!root_engine.valid()) return SearchSnapshot{};

    int stm = root_engine.side();
    if (root_engine.is_over()) {
        SearchSnapshot r;
        r.game_over = true;
        r.result = root_engine.result();
        r.stm = stm;
        r.finished = true;
        if (progress_fn) progress_fn(r);
        return r;
    }

    uint64_t root_hash = root_engine.hash();
    tree.prune(root_hash);
    Node* root = tree.get(root_hash);

    const int eff_batch = std::max(1, std::min(batch_size, 32));
    const int target_sims = max_sims > 0 ? max_sims : 50000000;

    std::vector<float> batch_in(static_cast<size_t>(eff_batch) * kTensorSize);
    std::vector<float> pol(static_cast<size_t>(eff_batch) * kPolicySize);
    std::vector<float> qv(static_cast<size_t>(eff_batch));
    std::vector<float> dv(static_cast<size_t>(eff_batch));
    std::vector<float> mv(static_cast<size_t>(eff_batch));

    if (!root->expanded && !stop_flag.load()) {
        root_engine.write_tensor(batch_in.data());
        if (!infer_fn(batch_in.data(), 1, pol.data(), qv.data(), dv.data(), mv.data())) {
            return SearchSnapshot{};
        }
        std::vector<uint32_t> legal = root_engine.legal_moves();
        if (legal.empty()) {
            root->terminal = true;
            root->expanded = true;
            const double tv = terminal_value(root_engine);
            root->lower = root->upper = (tv > 0.5 ? 1 : (tv < -0.5 ? -1 : 0));
        } else {
            double sum = 0.0;
            root->children.reserve(legal.size());
            for (uint32_t m : legal) {
                int idx = root_engine.policy_index(m);
                double prior = (idx >= 0 && idx < kPolicySize) ? std::max(0.0f, pol[idx]) : 1e-8;
                sum += prior;
                Engine child_eng = root_engine;
                child_eng.move(m);
                uint64_t h = child_eng.hash();
                root->children.push_back(Edge{prior, m, tree.get(h), h});
            }
            double norm = sum > 1e-12 ? sum : static_cast<double>(legal.size());
            for (auto& e : root->children) e.prior = sum > 1e-12 ? e.prior / norm : 1.0 / norm;
            root->expanded = true;
        }
    }

    const int reused = root->visits;
    int total = root->visits;
    int merges = 0;
    auto last_emit = std::chrono::steady_clock::now();

    struct Pending {
        Node* leaf;
        std::vector<Node*> path;
        std::vector<uint32_t> moves;
        Engine sim;
    };

    auto propagate_bounds = [](const std::vector<Node*>& bpath) {
        for (int i = static_cast<int>(bpath.size()) - 2; i >= 0; --i) {
            Node* parent = bpath[i];
            if (!parent->expanded || parent->children.empty()) break;
            bool any_child_loses = false;
            bool all_children_win = true;
            for (const auto& e : parent->children) {
                if (e.child->upper == -1) {
                    any_child_loses = true;
                    break;
                }
                if (e.child->lower != 1) {
                    all_children_win = false;
                }
            }
            int8_t nl = -1, nu = 1;
            if (any_child_loses) {
                nl = 1;
                nu = 1;
            } else if (all_children_win) {
                nl = -1;
                nu = -1;
            } else {
                break;
            }
            if (nl == parent->lower && nu == parent->upper) break;
            parent->lower = nl;
            parent->upper = nu;
        }
    };

    while (!stop_flag.load() && total < target_sims) {
        std::vector<Pending> pending;
        pending.reserve(eff_batch);
        std::unordered_set<Node*> in_flight;

        int attempts = 0;
        while (static_cast<int>(pending.size()) < eff_batch && attempts < eff_batch * 4 && !stop_flag.load()) {
            ++attempts;
            Node* node = root;
            std::vector<Node*> path{root};
            std::vector<uint32_t> path_moves;
            std::unordered_set<uint64_t> path_hashes{root_hash};
            bool rep = false;

            while (node->expanded && !node->terminal && !node->children.empty() &&
                   static_cast<int>(path_moves.size()) < kMaxSelectDepth) {
                double parent_q = node->q();
                double sqrt_n = std::sqrt(std::max(node->visits + node->vloss, 1));
                double visited_pol = 0.0;
                for (const auto& e : node->children) {
                    if (e.child->visits > 0 || e.child->vloss > 0) visited_pol += e.prior;
                }
                double fpu = std::max(parent_q - kFpuReduction * std::sqrt(std::max(visited_pol, 0.0)), -1.0);
                Edge* best = nullptr;
                double best_score = -1e18;
                for (auto& e : node->children) {
                    Node* c = e.child;
                    int started = c->visits + c->vloss;
                    double q_in_parent;
                    if (started > 0) {
                        double q_child = (c->value_sum + c->vloss + contempt * c->draw_sum) / started;
                        q_in_parent = -q_child;
                    } else {
                        q_in_parent = fpu;
                    }
                    double score = q_in_parent + cpuct * e.prior * sqrt_n / (1 + started);
                    if (c->upper == -1) score += 100.0;
                    else if (c->lower == 1) score -= 100.0;
                    if (score > best_score) {
                        best_score = score;
                        best = &e;
                    }
                }
                if (!best) break;
                if (path_hashes.count(best->hash)) {
                    rep = true;
                    break;
                }
                node = best->child;
                path.push_back(node);
                path_moves.push_back(best->move);
                path_hashes.insert(best->hash);
            }

            if (rep) {
                for (auto it = path.rbegin(); it != path.rend(); ++it) {
                    (*it)->visits += 1;
                    (*it)->draw_sum += 1.0;
                }
                ++total;
                continue;
            }
            if (node->terminal) {
                Engine sim = root_engine;
                for (uint32_t m : path_moves) sim.move(m);
                double tv = terminal_value(sim);
                node->lower = node->upper = (tv > 0.5 ? 1 : (tv < -0.5 ? -1 : 0));
                bool sign = true;
                for (auto it = path.rbegin(); it != path.rend(); ++it) {
                    (*it)->visits += 1;
                    (*it)->value_sum += sign ? tv : -tv;
                    (*it)->draw_sum += (tv == 0.0 ? 1.0 : 0.0);
                    sign = !sign;
                }
                propagate_bounds(path);
                ++total;
                continue;
            }
            if (in_flight.count(node)) continue;

            Engine sim = root_engine;
            for (uint32_t m : path_moves) sim.move(m);
            if (sim.is_over()) {
                node->terminal = true;
                node->expanded = true;
                double tv = terminal_value(sim);
                node->lower = node->upper = (tv > 0.5 ? 1 : (tv < -0.5 ? -1 : 0));
                bool sign = true;
                for (auto it = path.rbegin(); it != path.rend(); ++it) {
                    (*it)->visits += 1;
                    (*it)->value_sum += sign ? tv : -tv;
                    (*it)->draw_sum += (tv == 0.0 ? 1.0 : 0.0);
                    sign = !sign;
                }
                propagate_bounds(path);
                ++total;
                continue;
            }

            sim.write_tensor(batch_in.data() + pending.size() * kTensorSize);
            for (Node* n : path) n->vloss += kVirtualLoss;
            pending.push_back(Pending{node, std::move(path), std::move(path_moves), std::move(sim)});
            in_flight.insert(node);
        }

        if (!pending.empty()) {
            const int n_eval = static_cast<int>(pending.size());
            if (!infer_fn(batch_in.data(), n_eval, pol.data(), qv.data(), dv.data(), mv.data())) {
                for (Pending& p : pending) {
                    for (Node* n : p.path) n->vloss = std::max(0, n->vloss - kVirtualLoss);
                }
                break;
            }
            for (int i = 0; i < n_eval; ++i) {
                Pending& p = pending[i];
                if (!p.leaf->expanded) {
                    std::vector<uint32_t> legal = p.sim.legal_moves();
                    if (legal.empty() || p.sim.is_over()) {
                        p.leaf->terminal = true;
                        p.leaf->expanded = true;
                        const double tv = terminal_value(p.sim);
                        p.leaf->lower = p.leaf->upper = (tv > 0.5 ? 1 : (tv < -0.5 ? -1 : 0));
                    } else {
                        double sum = 0.0;
                        std::vector<double> priors;
                        priors.reserve(legal.size());
                        for (uint32_t m : legal) {
                            int idx = p.sim.policy_index(m);
                            double pr = (idx >= 0 && idx < kPolicySize)
                                            ? std::max(0.0f, pol[i * kPolicySize + idx])
                                            : 1e-8;
                            priors.push_back(pr);
                            sum += pr;
                        }
                        p.leaf->children.reserve(legal.size());
                        for (size_t k = 0; k < legal.size(); ++k) {
                            Engine child_eng = p.sim;
                            child_eng.move(legal[k]);
                            uint64_t h = child_eng.hash();
                            Node* child = tree.get(h);
                            if (child->visits > 0 || child->expanded) ++merges;
                            double norm = sum > 1e-12 ? priors[k] / sum : 1.0 / legal.size();
                            p.leaf->children.push_back(Edge{norm, legal[k], child, h});
                        }
                        p.leaf->expanded = true;
                    }
                }
                for (Node* n : p.path) n->vloss = std::max(0, n->vloss - kVirtualLoss);
                double v, dr;
                if (p.leaf->terminal) {
                    v = terminal_value(p.sim);
                    dr = (v == 0.0 ? 1.0 : 0.0);
                    p.leaf->lower = p.leaf->upper = (v > 0.5 ? 1 : (v < -0.5 ? -1 : 0));
                } else {
                    v = std::isfinite(qv[i]) ? std::clamp<double>(qv[i], -1.0, 1.0) : 0.0;
                    dr = std::isfinite(dv[i]) ? std::clamp<double>(dv[i], 0.0, 1.0) : 0.0;
                }
                bool sign = true;
                for (auto it = p.path.rbegin(); it != p.path.rend(); ++it) {
                    (*it)->visits += 1;
                    (*it)->value_sum += sign ? v : -v;
                    (*it)->draw_sum += dr;
                    sign = !sign;
                }
                if (p.leaf->terminal) {
                    propagate_bounds(p.path);
                }
            }
            total += n_eval;
        }

        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - last_emit).count();
        if (progress_fn && (dt > 0.14 || total >= target_sims || stop_flag.load())) {
            last_emit = now;
            progress_fn(collect_snapshot(root, root_engine, stm, reused, merges,
                                         total >= target_sims && !stop_flag.load()));
        }
    }

    SearchSnapshot final_snap = collect_snapshot(root, root_engine, stm, reused, merges,
                                                 !stop_flag.load() || total >= target_sims);
    if (progress_fn) progress_fn(final_snap);
    return final_snap;
}
