#include "fsf_engine.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QStandardPaths>

#include <algorithm>
#include <cmath>

namespace {

QString fsf_cache_root() {
    QString base = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
    if (base.isEmpty()) base = QDir::homePath() + "/.capablanca";
    return base + "/fsf";
}

double cp_to_winrate(int cp) {
    // Logistic curve calibrated to modern NNUE centipawn scale (~290 cp -> 73%).
    const double x = std::clamp(static_cast<double>(cp) / 290.0, -20.0, 20.0);
    return 1.0 / (1.0 + std::exp(-x));
}

QString format_pv_list(const QStringList& tokens, int max_plies = 12) {
    const int n = std::min<int>(max_plies, tokens.size());
    QString out;
    for (int i = 0; i < n; ++i) {
        if (i > 0) out += ' ';
        out += tokens[i];
    }
    return out;
}

}  // namespace

FsfEngine::FsfEngine(QObject* parent) : QObject(parent) {}

FsfEngine::~FsfEngine() {
    shutdown();
}

QString FsfEngine::detect_binary() {
    const QString app = QCoreApplication::applicationDirPath();
    const QString cwd = QDir::currentPath();
    const QString cache = fsf_cache_root();

    const QStringList dirs = {
        app,
        cache,
        cwd,
        QDir::cleanPath(cwd + "/python_src"),
        QDir::cleanPath(app + "/python_src"),
        QDir::cleanPath(app + "/../python_src"),
        QDir::cleanPath(app + "/../../python_src"),
    };
#ifdef Q_OS_WIN
    const QStringList names = {
        "fairy-stockfish-largeboard_x86-64-bmi2.exe",
        "fairy-stockfish-largeboard_x86-64-modern.exe",
        "fairy-stockfish-largeboard_x86-64.exe",
        "fairy-stockfish.exe",
    };
#else
    const QStringList names = {
        "fairy-stockfish-largeboard_x86-64-bmi2",
        "fairy-stockfish-largeboard_x86-64-modern",
        "fairy-stockfish-largeboard_x86-64",
        "fairy-stockfish-largeboard",
        "fairy-stockfish",
    };
#endif
    for (const QString& d : dirs) {
        if (d.isEmpty() || !QFileInfo(d).isDir()) continue;
        for (const QString& name : names) {
            const QString p = QDir(d).filePath(name);
            const QFileInfo fi(p);
            if (fi.exists() && fi.isFile() && fi.isExecutable()) return fi.absoluteFilePath();
        }
    }
    for (const QString& name : names) {
        const QString found = QStandardPaths::findExecutable(name);
        if (!found.isEmpty()) return found;
    }
    return {};
}

QString FsfEngine::detect_nnue() {
    const QString app = QCoreApplication::applicationDirPath();
    const QString cwd = QDir::currentPath();
    const QString cache = fsf_cache_root();

    const QStringList dirs = {
        app,
        cache,
        cwd,
        QDir::cleanPath(cwd + "/python_src"),
        QDir::cleanPath(app + "/python_src"),
        QDir::cleanPath(app + "/../python_src"),
        QDir::cleanPath(app + "/../../python_src"),
    };
    for (const QString& d : dirs) {
        if (d.isEmpty() || !QFileInfo(d).isDir()) continue;
        QDir dir(d);
        const QStringList matches =
            dir.entryList({"capablanca*.nnue", "*.nnue"}, QDir::Files, QDir::Size);
        for (const QString& f : matches) {
            const QFileInfo fi(dir.filePath(f));
            if (fi.size() > 1024 * 1024) return fi.absoluteFilePath();
        }
    }
    return {};
}

bool FsfEngine::start(const FsfConfig& cfg, QString* error) {
    shutdown();
    cfg_ = cfg;
    if (cfg_.binary_path.isEmpty() || !QFileInfo::exists(cfg_.binary_path)) {
        if (error) *error = "Файл Fairy-Stockfish не найден.";
        return false;
    }

    proc_ = new QProcess(this);
    proc_->setProcessChannelMode(QProcess::MergedChannels);
    connect(proc_, &QProcess::readyReadStandardOutput, this, &FsfEngine::on_ready_read);
    connect(proc_, &QProcess::finished, this, &FsfEngine::on_process_finished);
    connect(proc_, &QProcess::errorOccurred, this, &FsfEngine::on_process_error);

    proc_->start(cfg_.binary_path, {});
    if (!proc_->waitForStarted(3000)) {
        const QString msg = "Не удалось запустить Fairy-Stockfish: " + proc_->errorString();
        shutdown();
        if (error) *error = msg;
        return false;
    }

    uci_ok_ = false;
    ready_ = false;
    nnue_active_ = false;
    nnue_loaded_file_.clear();
    last_variant_set_ = false;
    last_multipv_ = -1;
    last_strength_applied_ = false;

    send_line("uci");
    if (!proc_->waitForReadyRead(3000)) {
        // Give it a brief second try.
        proc_->waitForReadyRead(2000);
    }
    on_ready_read();

    // Send baseline options + NNUE immediately so status reflects NNUE state right away.
    apply_options(false, std::clamp(cfg_.multipv, 1, 10), false);
    send_line("isready");

    QElapsedTimer wait_t;
    wait_t.start();
    while (!ready_ && wait_t.elapsed() < 5000 && proc_ && proc_->state() == QProcess::Running) {
        if (proc_->waitForReadyRead(100)) on_ready_read();
    }
    if (!ready_) {
        const QString msg = "Fairy-Stockfish не ответил на UCI-инициализацию.";
        shutdown();
        if (error) *error = msg;
        return false;
    }
    emit status_changed();
    return true;
}

void FsfEngine::shutdown() {
    searching_ = false;
    stopping_ = false;
    has_pending_ = false;
    ready_ = false;
    uci_ok_ = false;
    nnue_active_ = false;
    nnue_loaded_file_.clear();
    read_buf_.clear();
    pv_map_.clear();
    if (!proc_) return;
    proc_->disconnect(this);
    if (proc_->state() == QProcess::Running) {
        proc_->write("stop\nquit\n");
        proc_->waitForFinished(1200);
        if (proc_->state() == QProcess::Running) {
            proc_->kill();
            proc_->waitForFinished(500);
        }
    }
    delete proc_;
    proc_ = nullptr;
}

bool FsfEngine::running() const {
    return proc_ && proc_->state() == QProcess::Running && ready_;
}

void FsfEngine::update_config(const FsfConfig& cfg) {
    const bool bin_changed = (cfg.binary_path != cfg_.binary_path);
    const bool nnue_changed = (cfg.nnue_path != cfg_.nnue_path);
    const bool thr_changed = (cfg.threads != cfg_.threads);
    const bool hash_changed = (cfg.hash_mb != cfg_.hash_mb);
    cfg_ = cfg;
    if (!running() || bin_changed) {
        if (!cfg_.binary_path.isEmpty() && QFileInfo::exists(cfg_.binary_path)) {
            QString err;
            start(cfg_, &err);
            if (!err.isEmpty()) emit engine_error(err);
        }
        return;
    }
    if (searching_) stop_search();
    if (thr_changed) send_line(QString("setoption name Threads value %1").arg(std::clamp(cfg_.threads, 1, 128)));
    if (hash_changed) send_line(QString("setoption name Hash value %1").arg(std::clamp(cfg_.hash_mb, 16, 4096)));
    if (nnue_changed) {
        last_variant_set_ = false;
        apply_options(last_is_gothic_, std::clamp(cfg_.multipv, 1, 10), false);
    }
    emit status_changed();
}

void FsfEngine::apply_options(bool is_gothic, int multipv, bool apply_strength) {
    if (!proc_ || proc_->state() != QProcess::Running) return;

    if (!last_variant_set_ || last_is_gothic_ != is_gothic) {
        send_line(QString("setoption name Threads value %1").arg(std::clamp(cfg_.threads, 1, 128)));
        send_line(QString("setoption name Hash value %1").arg(std::clamp(cfg_.hash_mb, 16, 4096)));
        send_line("setoption name UCI_ShowWDL value true");
        send_line(QString("setoption name UCI_Variant value %1")
                      .arg(is_gothic ? "gothic" : "capablanca"));

        const bool has_nnue = !cfg_.nnue_path.isEmpty() && QFileInfo::exists(cfg_.nnue_path);
        nnue_active_ = false;
        nnue_loaded_file_.clear();
        if (has_nnue) {
            send_line("setoption name Use NNUE value true");
            send_line("setoption name EvalFile value " + cfg_.nnue_path);
        } else {
            send_line("setoption name Use NNUE value false");
        }
        last_variant_set_ = true;
        last_is_gothic_ = is_gothic;
        last_multipv_ = -1;
        last_strength_applied_ = !apply_strength;
    }

    const int mpv = std::clamp(multipv, 1, 10);
    if (last_multipv_ != mpv) {
        send_line(QString("setoption name MultiPV value %1").arg(mpv));
        last_multipv_ = mpv;
    }

    if (apply_strength) {
        if (cfg_.limit_strength) {
            send_line("setoption name UCI_LimitStrength value true");
            send_line(QString("setoption name UCI_Elo value %1").arg(std::clamp(cfg_.uci_elo, 500, 2850)));
            send_line("setoption name Skill Level value 20");
        } else {
            send_line("setoption name UCI_LimitStrength value false");
            send_line(QString("setoption name Skill Level value %1").arg(std::clamp(cfg_.skill_level, -20, 20)));
        }
        last_strength_applied_ = true;
    } else if (last_strength_applied_) {
        send_line("setoption name UCI_LimitStrength value false");
        send_line("setoption name Skill Level value 20");
        last_strength_applied_ = false;
    }
}

void FsfEngine::start_search(const FsfSearchRequest& req) {
    if (!running()) {
        QString err;
        if (!start(cfg_, &err)) {
            emit engine_error(err.isEmpty() ? "Fairy-Stockfish не запущен." : err);
            return;
        }
    }
    if (searching_ || stopping_) {
        pending_req_ = req;
        has_pending_ = true;
        if (!stopping_) {
            stopping_ = true;
            send_line("stop");
        }
        return;
    }
    dispatch_search(req);
}

void FsfEngine::stop_search() {
    has_pending_ = false;
    if (!running()) return;
    if (searching_ && !stopping_) {
        stopping_ = true;
        send_line("stop");
    }
}

void FsfEngine::dispatch_search(const FsfSearchRequest& req) {
    active_req_ = req;
    root_engine_ = Engine::from_moves(req.history, req.start_fen);
    if (!root_engine_.valid()) return;
    root_stm_ = root_engine_.side();

    if (root_engine_.is_over()) {
        SearchResult r;
        r.game_over = true;
        r.result = root_engine_.result();
        r.stm = root_stm_;
        r.is_uci = true;
        r.token = req.token;
        r.finished = true;
        emit snapshot(r);
        return;
    }

    pv_map_.clear();
    best_depth_ = 0;
    best_seldepth_ = 0;
    best_nodes_ = 0;
    best_nps_ = 0;
    emit_timer_.restart();

    apply_options(req.is_gothic, req.multipv, req.apply_strength_limit);

    // Position command: standard startpos for both Capablanca and Gothic when no custom FEN.
    QString pos_cmd = "position startpos";
    if (!req.start_fen.empty() && !req.is_gothic) {
        pos_cmd = "position fen " + QString::fromStdString(req.start_fen);
    }
    if (!req.history.empty()) {
        pos_cmd += " moves";
        for (uint32_t m : req.history) {
            pos_cmd += ' ';
            pos_cmd += QString::fromStdString(move_uci(m));
        }
    }
    send_line(pos_cmd);

    QString go_cmd = "go";
    if (req.max_time_ms > 0) {
        go_cmd += QString(" movetime %1").arg(req.max_time_ms);
    } else if (req.max_nodes > 0) {
        go_cmd += QString(" nodes %1").arg(req.max_nodes);
    } else if (req.max_depth > 0) {
        go_cmd += QString(" depth %1").arg(req.max_depth);
    } else {
        go_cmd += " infinite";
    }

    searching_ = true;
    stopping_ = false;
    send_line(go_cmd);
}

void FsfEngine::send_line(const QString& line) {
    if (!proc_ || proc_->state() != QProcess::Running) return;
    QByteArray bytes = line.toUtf8();
    bytes.append('\n');
    proc_->write(bytes);
}

void FsfEngine::on_ready_read() {
    if (!proc_) return;
    read_buf_.append(proc_->readAllStandardOutput());
    int nl = -1;
    while ((nl = read_buf_.indexOf('\n')) >= 0) {
        QByteArray raw = read_buf_.left(nl);
        read_buf_.remove(0, nl + 1);
        if (!raw.isEmpty() && raw.endsWith('\r')) raw.chop(1);
        const QString line = QString::fromUtf8(raw).trimmed();
        if (!line.isEmpty()) handle_line(line);
    }
}

void FsfEngine::on_process_finished(int, QProcess::ExitStatus) {
    const bool was_searching = searching_;
    searching_ = false;
    stopping_ = false;
    ready_ = false;
    nnue_active_ = false;
    emit status_changed();
    if (was_searching) emit engine_error("Процесс Fairy-Stockfish неожиданно завершился.");
}

void FsfEngine::on_process_error(QProcess::ProcessError) {
    if (!proc_) return;
    emit engine_error("Ошибка Fairy-Stockfish: " + proc_->errorString());
}

uint32_t FsfEngine::resolve_uci_move(const QString& uci, Engine& pos) const {
    const std::string want = uci.trimmed().toLower().toStdString();
    for (uint32_t m : pos.legal_moves()) {
        if (move_uci(m) == want) return m;
    }
    return 0;
}

void FsfEngine::handle_line(const QString& line) {
    if (line.startsWith("id name ")) {
        engine_name_ = line.mid(8).trimmed();
        return;
    }
    if (line == "uciok") {
        uci_ok_ = true;
        return;
    }
    if (line == "readyok") {
        ready_ = true;
        emit status_changed();
        return;
    }
    if (line.startsWith("info string ")) {
        const QString msg = line.mid(12);
        if (msg.contains("NNUE evaluation using", Qt::CaseInsensitive) &&
            msg.contains("enabled", Qt::CaseInsensitive)) {
            nnue_active_ = true;
            nnue_loaded_file_ = QFileInfo(cfg_.nnue_path).fileName();
            emit status_changed();
        } else if (msg.contains("classical evaluation", Qt::CaseInsensitive) ||
                   msg.contains("NNUE", Qt::CaseInsensitive) && msg.contains("failed", Qt::CaseInsensitive)) {
            nnue_active_ = false;
            nnue_loaded_file_.clear();
            emit status_changed();
        }
        return;
    }

    if (line.startsWith("bestmove ")) {
        const QStringList parts = line.split(' ', Qt::SkipEmptyParts);
        const QString bm_str = parts.value(1);
        const bool was_stopping = stopping_;
        searching_ = false;
        stopping_ = false;

        if (!was_stopping && !has_pending_) {
            Engine probe = root_engine_;
            const uint32_t bm = resolve_uci_move(bm_str, probe);
            emit_current_snapshot(true, bm);
        }

        if (has_pending_) {
            FsfSearchRequest next = pending_req_;
            has_pending_ = false;
            dispatch_search(next);
        }
        return;
    }

    if (!searching_ || stopping_ || !line.startsWith("info ")) return;

    const QStringList toks = line.split(' ', Qt::SkipEmptyParts);
    int depth = 0;
    int seldepth = 0;
    int multipv = 1;
    bool has_cp = false;
    int cp = 0;
    int mate_in = 0;
    bool is_bound = false;
    bool has_wdl = false;
    int wdl_w = 0, wdl_d = 0, wdl_l = 0;
    int64_t nodes = 0;
    int64_t nps = 0;
    QStringList pv_tokens;

    for (int i = 1; i < toks.size(); ++i) {
        const QString& k = toks[i];
        if (k == "depth" && i + 1 < toks.size()) {
            depth = toks[++i].toInt();
        } else if (k == "seldepth" && i + 1 < toks.size()) {
            seldepth = toks[++i].toInt();
        } else if (k == "multipv" && i + 1 < toks.size()) {
            multipv = toks[++i].toInt();
        } else if (k == "nodes" && i + 1 < toks.size()) {
            nodes = toks[++i].toLongLong();
        } else if (k == "nps" && i + 1 < toks.size()) {
            nps = toks[++i].toLongLong();
        } else if (k == "score" && i + 2 < toks.size()) {
            const QString kind = toks[++i];
            const int val = toks[++i].toInt();
            if (kind == "cp") {
                has_cp = true;
                cp = val;
            } else if (kind == "mate") {
                mate_in = val;
            }
            if (i + 1 < toks.size() && (toks[i + 1] == "lowerbound" || toks[i + 1] == "upperbound")) {
                is_bound = true;
                ++i;
            }
        } else if (k == "wdl" && i + 3 < toks.size()) {
            wdl_w = toks[++i].toInt();
            wdl_d = toks[++i].toInt();
            wdl_l = toks[++i].toInt();
            has_wdl = true;
        } else if (k == "pv") {
            for (int j = i + 1; j < toks.size(); ++j) pv_tokens.push_back(toks[j]);
            break;
        }
    }

    if (pv_tokens.isEmpty() || (!has_cp && mate_in == 0)) return;
    if (is_bound && pv_map_.contains(multipv) && pv_map_[multipv].depth >= depth) return;

    Engine sim = root_engine_;
    QVector<uint32_t> pv_moves;
    pv_moves.reserve(pv_tokens.size());
    for (const QString& mv_str : pv_tokens) {
        const uint32_t m = resolve_uci_move(mv_str, sim);
        if (m == 0) break;
        pv_moves.push_back(m);
        sim.move(m);
    }
    if (pv_moves.isEmpty()) return;

    MoveStat st;
    st.move = pv_moves.front();
    st.is_uci = true;
    st.depth = depth;
    st.seldepth = seldepth;
    st.nodes = nodes;
    st.nps = nps;
    st.visits = static_cast<int>(std::min<int64_t>(nodes, INT32_MAX));
    st.has_cp = has_cp;
    st.cp = cp;
    st.mate_in = mate_in;
    st.mate = (mate_in > 0);

    if (mate_in != 0) {
        st.w = (mate_in > 0) ? 1.0 : 0.0;
        st.d = 0.0;
        st.l = (mate_in > 0) ? 0.0 : 1.0;
        st.q = (mate_in > 0) ? 1.0 : -1.0;
    } else if (has_wdl && (wdl_w + wdl_d + wdl_l) > 0) {
        const double sum = static_cast<double>(wdl_w + wdl_d + wdl_l);
        st.w = wdl_w / sum;
        st.d = wdl_d / sum;
        st.l = wdl_l / sum;
        st.q = std::clamp(st.w - st.l, -1.0, 1.0);
    } else {
        const double wr = cp_to_winrate(cp);
        st.q = std::clamp(2.0 * wr - 1.0, -1.0, 1.0);
        st.d = std::max(0.0, 1.0 - std::abs(st.q)) * 0.5;
        st.w = std::clamp(wr - 0.5 * st.d, 0.0, 1.0);
        st.l = std::clamp(1.0 - st.w - st.d, 0.0, 1.0);
    }

    st.pv = format_pv_list(pv_tokens, 14);
    st.pv_moves = pv_moves;

    pv_map_[multipv] = st;
    if (depth >= best_depth_) {
        best_depth_ = depth;
        best_seldepth_ = std::max(best_seldepth_, seldepth);
    }
    best_nodes_ = std::max(best_nodes_, nodes);
    best_nps_ = nps > 0 ? nps : best_nps_;

    if (emit_timer_.elapsed() >= 75 || (multipv == 1 && depth <= 4)) {
        emit_timer_.restart();
        emit_current_snapshot(false);
    }
}

void FsfEngine::emit_current_snapshot(bool finished, uint32_t bestmove_override) {
    SearchResult r;
    r.game_over = false;
    r.stm = root_stm_;
    r.is_uci = true;
    r.depth = best_depth_;
    r.seldepth = best_seldepth_;
    r.nodes = best_nodes_;
    r.nps = best_nps_;
    r.sims = static_cast<int>(std::min<int64_t>(best_nodes_, INT32_MAX));
    r.token = active_req_.token;
    r.finished = finished;

    for (auto it = pv_map_.cbegin(); it != pv_map_.cend(); ++it) {
        r.moves.push_back(it.value());
    }

    if (r.moves.isEmpty() && bestmove_override != 0) {
        MoveStat st;
        st.move = bestmove_override;
        st.is_uci = true;
        st.depth = best_depth_;
        st.nodes = best_nodes_;
        st.nps = best_nps_;
        st.w = 0.25;
        st.d = 0.50;
        st.l = 0.25;
        st.q = 0.0;
        st.pv = QString::fromStdString(move_uci(bestmove_override));
        st.pv_moves = {bestmove_override};
        r.moves.push_back(st);
    } else if (finished && bestmove_override != 0 && !r.moves.isEmpty() &&
               r.moves.front().move != bestmove_override) {
        // Ensure chosen bestmove is at index 0 for play mode.
        int found = -1;
        for (int i = 0; i < r.moves.size(); ++i) {
            if (r.moves[i].move == bestmove_override) {
                found = i;
                break;
            }
        }
        if (found > 0) {
            MoveStat bm = r.moves.takeAt(found);
            r.moves.prepend(bm);
        } else if (found < 0) {
            MoveStat bm;
            bm.move = bestmove_override;
            bm.is_uci = true;
            bm.pv = QString::fromStdString(move_uci(bestmove_override));
            bm.pv_moves = {bestmove_override};
            r.moves.prepend(bm);
        }
    }

    if (!r.moves.isEmpty()) {
        const MoveStat& top = r.moves.front();
        r.root_q = top.q;
        r.root_d = top.d;
        r.has_cp = top.has_cp;
        r.root_cp = (root_stm_ == 0) ? top.cp : -top.cp;
        r.root_mate_in = (root_stm_ == 0) ? top.mate_in : -top.mate_in;
    }

    emit snapshot(r);
}
