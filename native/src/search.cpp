#include "search.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <unordered_set>

namespace {

// Terminal value from the side to move's point of view, then flipped to White.
double terminal_value(Engine& sim) {
    float r = sim.result();
    return sim.side() == 0 ? r : -r;
}

}  // namespace

Node* Tree::get(uint64_t hash) {
    auto it = map_.find(hash);
    if (it != map_.end()) return it->second;
    arena_.emplace_back();
    Node* n = &arena_.back();
    map_[hash] = n;
    return n;
}

Node* Tree::find(uint64_t hash) const {
    auto it = map_.find(hash);
    return it == map_.end() ? nullptr : it->second;
}

void Tree::clear() {
    map_.clear();
    arena_.clear();
}

void Tree::prune(uint64_t root_hash) {
    Node* root = find(root_hash);
    if (!root) {
        clear();
        return;
    }
    std::unordered_map<const Node*, Node*> remap;
    std::deque<Node> next_arena;
    std::unordered_map<uint64_t, Node*> next_map;

    std::vector<std::pair<uint64_t, const Node*>> stack{{root_hash, root}};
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
    (void)stack;
    map_.swap(next_map);
    arena_.swap(next_arena);
}

Search::Search(Tree* tree, Net* net, std::vector<uint32_t> history, std::string start_fen,
               int max_sims, double cpuct, double contempt, quint64 token,
               QThread* prev, QObject* parent, int max_time_ms)
    : QThread(parent),
      tree_(tree),
      net_(net),
      history_(std::move(history)),
      start_fen_(std::move(start_fen)),
      max_sims_(max_sims > 0 ? max_sims : 50'000'000),
      max_time_ms_(max_time_ms),
      cpuct_(cpuct),
      contempt_(contempt),
      token_(token),
      prev_(prev) {}

void Search::stop() { running_ = false; }

void Search::run() {
    if (prev_) {
        prev_->wait();
        prev_ = nullptr;
    }
    if (!running_) return;

    const auto search_start = std::chrono::steady_clock::now();

    // Root position: replay the game, not a copy of the previous search root.
    Engine root_engine = Engine::from_moves(history_, start_fen_);
    if (!root_engine.valid()) return;
    int stm = root_engine.side();

    if (root_engine.is_over()) {
        SearchResult r;
        r.game_over = true;
        r.result = root_engine.result();
        r.stm = stm;
        r.token = token_;
        emit snapshot(r);
        return;
    }

    uint64_t root_hash = root_engine.hash();
    Node* root = tree_->get(root_hash);

    if (!root->expanded) {
        std::vector<float> tensor = root_engine.tensor();
        std::vector<float> pol, q, d, m;
        net_->infer(tensor.data(), 1, pol, q, d, m);
        std::vector<uint32_t> legal = root_engine.legal_moves();
        if (legal.empty()) {
            root->terminal = true;
            root->expanded = true;
        } else {
            double sum = 0.0;
            root->children.reserve(legal.size());
            for (uint32_t mv : legal) {
                int idx = root_engine.policy_index(mv);
                double prior = (idx >= 0 && idx < POLICY_SIZE) ? pol[idx] : 1e-8;
                sum += prior;
                Engine child_eng = root_engine;
                child_eng.move(mv);
                uint64_t h = child_eng.hash();
                root->children.push_back(Edge{prior, mv, tree_->get(h), h});
            }
            double norm = sum > 1e-12 ? sum : static_cast<double>(legal.size());
            for (auto& e : root->children) e.prior = sum > 1e-12 ? e.prior / norm : 1.0 / norm;
            root->expanded = true;
        }
    }

    const int reused = root->visits;
    int total = root->visits;
    int merges = 0;
    const int batch = net_->batch_size();
    auto last_emit = std::chrono::steady_clock::now();

    while (running_ && total < max_sims_) {
        if (max_time_ms_ > 0 && total > 0 && root->visits > 0) {
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - search_start)
                    .count();
            if (elapsed_ms >= max_time_ms_) break;
        }
        std::vector<std::vector<float>> tensors;
        struct Pending {
            Node* leaf;
            std::vector<Node*> path;
            std::vector<uint32_t> moves;
            Engine sim;
        };
        std::vector<Pending> pending;
        std::unordered_set<Node*> in_flight;

        int attempts = 0;
        while (static_cast<int>(tensors.size()) < batch && attempts < batch * 4 && running_) {
            ++attempts;

            // --- selection ---------------------------------------------------
            Node* node = root;
            std::vector<Node*> path{root};
            std::vector<uint32_t> path_moves;
            std::unordered_set<uint64_t> path_hashes{root_hash};
            bool rep = false;
            while (node->expanded && !node->terminal && !node->children.empty() &&
                   static_cast<int>(path_moves.size()) < MAX_SELECT_DEPTH) {
                double parent_q = node->q();
                double sqrt_n = std::sqrt(std::max(node->visits + node->vloss, 1));
                double visited_pol = 0.0;
                for (const auto& e : node->children)
                    if (e.child->visits > 0 || e.child->vloss > 0) visited_pol += e.prior;
                double fpu = std::max(parent_q - FPU_REDUCTION * std::sqrt(std::max(visited_pol, 0.0)),
                                      -1.0);
                Edge* best = nullptr;
                double best_score = -1e18;
                for (auto& e : node->children) {
                    Node* c = e.child;
                    int started = c->visits + c->vloss;
                    double q_in_parent;
                    if (started > 0) {
                        double q_child =
                            (c->value_sum + c->vloss + contempt_ * c->draw_sum) / started;
                        q_in_parent = -q_child;
                    } else {
                        q_in_parent = fpu;
                    }
                    double score = q_in_parent + cpuct_ * e.prior * sqrt_n / (1 + started);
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

            auto vloss = [&](int delta) {
                for (Node* n : path) n->vloss = std::max(0, n->vloss + delta);
            };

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
                for (uint32_t mv : path_moves) sim.move(mv);
                double tv = terminal_value(sim);
                bool sign = true;
                for (auto it = path.rbegin(); it != path.rend(); ++it) {
                    (*it)->visits += 1;
                    (*it)->value_sum += sign ? tv : -tv;
                    (*it)->draw_sum += (tv == 0.0 ? 1.0 : 0.0);
                    sign = !sign;
                }
                ++total;
                continue;
            }
            if (in_flight.count(node)) continue;

            Engine sim = root_engine;
            for (uint32_t mv : path_moves) sim.move(mv);
            if (sim.is_over()) {
                node->terminal = true;
                node->expanded = true;
                double tv = terminal_value(sim);
                bool sign = true;
                for (auto it = path.rbegin(); it != path.rend(); ++it) {
                    (*it)->visits += 1;
                    (*it)->value_sum += sign ? tv : -tv;
                    (*it)->draw_sum += (tv == 0.0 ? 1.0 : 0.0);
                    sign = !sign;
                }
                ++total;
                continue;
            }

            tensors.push_back(sim.tensor());
            pending.push_back(Pending{node, path, path_moves, std::move(sim)});
            in_flight.insert(node);
            vloss(VIRTUAL_LOSS);
        }

        if (!pending.empty()) {
            std::vector<float> batch_in;
            batch_in.reserve(tensors.size() * INPUT_PLANES * 80);
            for (const auto& t : tensors) batch_in.insert(batch_in.end(), t.begin(), t.end());
            std::vector<float> pol, qv, dv, mv;
            net_->infer(batch_in.data(), static_cast<int>(tensors.size()), pol, qv, dv, mv);

            for (size_t i = 0; i < pending.size(); ++i) {
                Pending& p = pending[i];
                if (!p.leaf->expanded) {
                    std::vector<uint32_t> legal = p.sim.legal_moves();
                    if (legal.empty()) {
                        p.leaf->terminal = true;
                        p.leaf->expanded = true;
                    } else {
                        double sum = 0.0;
                        std::vector<double> priors;
                        priors.reserve(legal.size());
                        for (uint32_t m : legal) {
                            int idx = p.sim.policy_index(m);
                            double pr = (idx >= 0 && idx < POLICY_SIZE)
                                            ? pol[i * POLICY_SIZE + idx]
                                            : 1e-8;
                            priors.push_back(pr);
                            sum += pr;
                        }
                        p.leaf->children.reserve(legal.size());
                        for (size_t k = 0; k < legal.size(); ++k) {
                            Engine child_eng = p.sim;
                            child_eng.move(legal[k]);
                            uint64_t h = child_eng.hash();
                            Node* child = tree_->get(h);
                            if (child->visits > 0 || child->expanded) ++merges;
                            double norm = sum > 1e-12 ? priors[k] / sum : 1.0 / legal.size();
                            p.leaf->children.push_back(Edge{norm, legal[k], child, h});
                        }
                        p.leaf->expanded = true;
                    }
                }
                for (Node* n : p.path) n->vloss = std::max(0, n->vloss - VIRTUAL_LOSS);
                double v = qv[i];
                double dr = dv[i];
                bool sign = true;
                for (auto it = p.path.rbegin(); it != p.path.rend(); ++it) {
                    (*it)->visits += 1;
                    (*it)->value_sum += sign ? v : -v;
                    (*it)->draw_sum += dr;
                    sign = !sign;
                }
            }
            total += static_cast<int>(pending.size());
        }

        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - last_emit).count();
        if (dt > 0.13 || total >= max_sims_ || !running_) {
            last_emit = now;
            emit snapshot(collect(root, root_engine, stm, reused, merges, token_,
                                  total >= max_sims_));
        }
        QThread::msleep(1);
    }

    if (running_)
        emit snapshot(collect(root, root_engine, stm, reused, merges, token_, true));
}

SearchResult Search::collect(const Node* root, const Engine& root_engine, int stm,
                             int reused, int merges, quint64 token, bool finished) {
    SearchResult res;
    res.stm = stm;
    res.sims = root->visits;
    res.root_q = root->q();
    res.root_d = root->visits ? root->draw_sum / root->visits : 0.0;
    res.token = token;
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
        s.mate = c->terminal && c->value_sum <= -n + 1e-6;

        // Principal variation: best child by visits, up to PV_DEPTH.
        QVector<uint32_t> pv{e.move};
        Engine sim = root_engine;
        sim.move(e.move);
        std::unordered_set<uint64_t> seen;
        const Node* node = c;
        for (int d = 0; d < PV_DEPTH; ++d) {
            if (node->terminal || !node->expanded || node->children.empty()) break;
            const Edge* best = nullptr;
            for (const auto& ce : node->children)
                if (ce.child->visits > 0 && (!best || ce.child->visits > best->child->visits))
                    best = &ce;
            if (!best) break;
            pv.push_back(best->move);
            if (!sim.move(best->move)) break;
            if (seen.count(best->hash)) break;
            seen.insert(best->hash);
            node = best->child;
        }
        s.pv_moves = pv;

        // Build the PV text with check/mate marks.
        Engine mark_engine = root_engine;
        QString text;
        for (int k = 0; k < pv.size(); ++k) {
            if (!mark_engine.move(pv[k])) break;
            if (k) text += ' ';
            text += QString::fromStdString(move_uci(pv[k]));
            bool mate = mark_engine.is_over() && std::abs(mark_engine.result()) > 0.5f;
            QString mark;
            if (mate) {
                mark = "#";
            } else if (mark_engine.is_check()) {
                mark = "+";
            }
            if (k == 0) s.move_mark = mark;
            text += mark;
            if (mate) break;
        }
        s.pv = text;
        res.moves.push_back(std::move(s));
    }

    std::sort(res.moves.begin(), res.moves.end(), [](const MoveStat& a, const MoveStat& b) {
        if (a.mate != b.mate) return a.mate;
        return a.visits > b.visits;
    });
    return res;
}
