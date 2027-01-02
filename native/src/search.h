// MCTS for the analysis GUI — the same algorithm the Python GUI runs
// (gui.py: SearchThread), ported so the native frontend behaves identically:
// transposition merging by position hash, tree reuse across moves, virtual
// loss, FPU reduction, contempt, and batched network evaluation.

#pragma once

#include <QMetaType>
#include <QString>
#include <QThread>
#include <QVector>

#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine.h"
#include "net.h"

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
    std::vector<Edge> children;

    double q() const {
        int d = visits + vloss;
        return d > 0 ? (value_sum + vloss) / d : 0.0;
    }
};

// Position-keyed node arena. Nodes are never freed during a search: the tree is
// reused across moves so the same position keeps its statistics.
class Tree {
public:
    Node* get(uint64_t hash);   // create when missing
    Node* find(uint64_t hash) const;
    void clear();
    // Drops entries unreachable from `root_hash` when the table grows past TT_MAX_NODES.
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
    bool is_uci = false;
    bool has_cp = false;
    int cp = 0;
    int mate_in = 0;  // signed from side-to-move POV: >0 mates in N, <0 mated in N
    int depth = 0;
    int seldepth = 0;
    int64_t nodes = 0;
    int64_t nps = 0;
    QString move_mark;
    QString pv;
    QVector<uint32_t> pv_moves;
};

struct SearchResult {
    bool game_over = false;
    float result = 0.0f;
    int stm = 0;
    int sims = 0;
    double root_q = 0.0;
    double root_d = 0.0;
    bool is_uci = false;
    bool has_cp = false;
    int root_cp = 0;       // White POV centipawns
    int root_mate_in = 0;  // White POV mate in N (>0 white mates, <0 black mates)
    int depth = 0;
    int seldepth = 0;
    int64_t nodes = 0;
    int64_t nps = 0;
    QVector<MoveStat> moves;
    quint64 token = 0;
    int merges = 0;
    int reused = 0;
    bool finished = true;
};
Q_DECLARE_METATYPE(SearchResult)

class Search : public QThread {
    Q_OBJECT
public:
    Search(Tree* tree, Net* net, std::vector<uint32_t> history, std::string start_fen,
           int max_sims, double cpuct, double contempt, quint64 token,
           QThread* prev = nullptr, QObject* parent = nullptr, int max_time_ms = 0);

    void stop();  // asks the worker to return after the current batch
    quint64 token() const { return token_; }

    static SearchResult collect(const Node* root, const Engine& root_engine, int stm,
                                int reused, int merges, quint64 token, bool finished);

signals:
    void snapshot(const SearchResult& result);

protected:
    void run() override;

private:
    Tree* tree_;
    Net* net_;
    std::vector<uint32_t> history_;
    std::string start_fen_;
    int max_sims_;
    int max_time_ms_;
    double cpuct_;
    double contempt_;
    quint64 token_;
    QThread* prev_ = nullptr;
    volatile bool running_ = true;
};

// Search constants shared with the Python GUI.
constexpr double FPU_REDUCTION = 0.330;
constexpr int VIRTUAL_LOSS = 3;
constexpr int MAX_SELECT_DEPTH = 160;
constexpr int PV_DEPTH = 10;
constexpr size_t TT_MAX_NODES = 500'000;
