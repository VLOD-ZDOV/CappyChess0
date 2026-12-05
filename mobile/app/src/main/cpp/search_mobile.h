#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine.h"

struct BookMoveStat {
    uint32_t move = 0;
    uint32_t w = 0;
    uint32_t d = 0;
    uint32_t l = 0;
};

struct TrapLine {
    std::vector<uint32_t> prefix;
    uint32_t trap_move = 0;
    uint32_t w = 0;
    uint32_t d = 0;
    uint32_t l = 0;
    double score = 0.0;
    bool has_bait = false;
};

class BookReader {
public:
    ~BookReader();
    bool open_fd(int dup_fd, int64_t offset, int64_t length);
    void close();
    std::vector<BookMoveStat> lookup(uint64_t key) const;
    std::vector<TrapLine> find_traps(const std::string& start_fen, uint32_t min_games,
                                     double min_win_pct, int max_depth, int max_results) const;
    uint32_t num_positions() const { return num_positions_; }

private:
    int fd_ = -1;
    int64_t base_offset_ = 0;
    int64_t total_len_ = 0;
    uint32_t num_positions_ = 0;
    uint32_t num_moves_ = 0;
};

struct Node;

struct Edge {
    double prior = 0.0;
    uint32_t move = 0;
    Node* child = nullptr;
    uint64_t hash = 0;
};

struct Node {
    int visits = 0;
    int vloss = 0;
    double value_sum = 0.0;
    double draw_sum = 0.0;
    bool expanded = false;
    bool terminal = false;
    int8_t lower = -1;
    int8_t upper = 1;
    std::vector<Edge> children;

    double q() const {
        int d = visits + vloss;
        return d > 0 ? (value_sum + vloss) / d : 0.0;
    }
};

class MctsTree {
public:
    Node* get(uint64_t hash);
    Node* find(uint64_t hash) const;
    void clear();
    void prune(uint64_t root_hash);
    size_t size() const { return map_.size(); }

private:
    std::unordered_map<uint64_t, Node*> map_;
    std::deque<Node> arena_;
};

struct MoveStat {
    uint32_t move = 0;
    int visits = 0;
    double frac = 0.0;
    double prior = 0.0;
    double q = 0.0;
    double d = 0.0;
    double w = 0.0;
    double l = 0.0;
    bool mate = false;
    std::string move_mark;
    std::string pv_text;
    std::vector<uint32_t> pv_moves;
};

struct SearchSnapshot {
    bool game_over = false;
    float result = 0.0f;
    int stm = 0;
    int sims = 0;
    double root_q = 0.0;
    double root_d = 0.0;
    int merges = 0;
    int reused = 0;
    bool finished = true;
    std::vector<MoveStat> moves;
};

// Inference callback: `planes` holds `batch * 139 * 80` floats.
// Output arrays must hold `batch * 7000`, `batch`, `batch`, `batch` floats.
using InferCallback = std::function<bool(const float* planes, int batch,
                                         float* out_pol, float* out_q,
                                         float* out_d, float* out_m)>;
using ProgressCallback = std::function<void(const SearchSnapshot&)>;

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
    const ProgressCallback& progress_fn);
