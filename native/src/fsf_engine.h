// Persistent UCI driver for Fairy-Stockfish 14 LB (Capablanca & Gothic + NNUE).

#pragma once

#include <QElapsedTimer>
#include <QMap>
#include <QObject>
#include <QProcess>
#include <QString>

#include <cstdint>
#include <string>
#include <vector>

#include "engine.h"
#include "search.h"

struct FsfConfig {
    QString binary_path;
    QString nnue_path;
    int threads = 4;
    int hash_mb = 128;
    int multipv = 5;
    int skill_level = 20;      // -20..20 (20 = full strength)
    bool limit_strength = false;
    int uci_elo = 2000;        // 500..2850
};

struct FsfSearchRequest {
    std::vector<uint32_t> history;
    std::string start_fen;
    bool is_gothic = false;
    int multipv = 5;
    int64_t max_nodes = 0;     // 0 = unlimited (unless max_time_ms or max_depth set)
    int max_time_ms = 0;       // 0 = unlimited
    int max_depth = 0;         // 0 = unlimited
    bool apply_strength_limit = false;  // true in Play modes, false in Analysis
    quint64 token = 0;
};

class FsfEngine : public QObject {
    Q_OBJECT
public:
    explicit FsfEngine(QObject* parent = nullptr);
    ~FsfEngine() override;

    static QString detect_binary();
    static QString detect_nnue();

    bool start(const FsfConfig& cfg, QString* error = nullptr);
    void shutdown();

    bool running() const;
    bool ready() const { return ready_; }
    bool nnue_active() const { return nnue_active_; }
    QString engine_name() const { return engine_name_; }
    QString nnue_loaded_file() const { return nnue_loaded_file_; }
    const FsfConfig& config() const { return cfg_; }

    void update_config(const FsfConfig& cfg);
    void start_search(const FsfSearchRequest& req);
    void stop_search();

signals:
    void snapshot(const SearchResult& result);
    void status_changed();
    void engine_error(const QString& message);

private slots:
    void on_ready_read();
    void on_process_finished(int exit_code, QProcess::ExitStatus status);
    void on_process_error(QProcess::ProcessError err);

private:
    void send_line(const QString& line);
    void handle_line(const QString& line);
    void apply_options(bool is_gothic, int multipv, bool apply_strength);
    void dispatch_search(const FsfSearchRequest& req);
    void emit_current_snapshot(bool finished, uint32_t bestmove_override = 0);
    uint32_t resolve_uci_move(const QString& uci, Engine& pos) const;

    QProcess* proc_ = nullptr;
    QByteArray read_buf_;
    FsfConfig cfg_;

    bool uci_ok_ = false;
    bool ready_ = false;
    bool searching_ = false;
    bool stopping_ = false;
    bool has_pending_ = false;
    FsfSearchRequest active_req_;
    FsfSearchRequest pending_req_;

    bool last_variant_set_ = false;
    bool last_is_gothic_ = false;
    int last_multipv_ = -1;
    bool last_strength_applied_ = false;

    QString engine_name_ = "Fairy-Stockfish";
    bool nnue_active_ = false;
    QString nnue_loaded_file_;

    Engine root_engine_;
    int root_stm_ = 0;
    QMap<int, MoveStat> pv_map_;  // multipv (1-based) -> latest MoveStat
    int best_depth_ = 0;
    int best_seldepth_ = 0;
    int64_t best_nodes_ = 0;
    int64_t best_nps_ = 0;
    QElapsedTimer emit_timer_;
};
