// Main window: board, eval bar, analysis/book/archive, moves table, training, settings.

#pragma once

#include <QMainWindow>
#include <QMap>

#include <chrono>
#include <cstdint>
#include <vector>

#include "engine.h"
#include "fsf_engine.h"
#include "gamelog.h"
#include "net.h"
#include "search.h"

class AnalysisPanel;
class ArchiveDialog;
class ArchiveLoadThread;
class ArchivePanel;
class BookPanel;
class BoardWidget;
class EvalBar;
class EvalGraph;
class NetSync;
class TheoryPanel;
class TrainerTab;
class QCheckBox;
class QComboBox;
class QFrame;
class QLabel;
class QLineEdit;
class QPushButton;
class QSpinBox;
class QTabWidget;
class QTableWidget;
class QTimer;

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    MainWindow();
    ~MainWindow() override;

    // Used by CLI flags and the headless screenshot harness.
    void select_tab(int index);
    void select_right_tab(int index);
    void set_variant(int index);
    void set_engine_by_name(const QString& name);
    void set_pieces_by_name(const QString& name);
    void set_device_by_name(const QString& dev);
    void open_net_cli(const QString& path);
    void open_archive_cli(const QString& dir);
    void open_pgn(const QString& path = QString());
    void start_training();
    void download_net_now() { download_latest_net(); }
    void set_mode(int index);
    void start_analysis();
    void test_move(const QString& uci);
    void set_headless(bool on) { headless_ = on; }
    void open_cuda_dialog_cli() { open_cuda_setup_dialog(false); }

protected:
    void closeEvent(QCloseEvent*) override;

private:
    enum class Purpose { Analysis, Hint, Compare, Engine };
    enum class EngineKind { NeuralNet = 0, Stockfish = 1 };

    bool use_fsf() const { return engine_kind_ == EngineKind::Stockfish; }
    bool active_engine_ready() const;
    void on_engine_changed(int index);
    bool ensure_fsf_started(bool show_error = false);
    void apply_fsf_settings(bool restart_if_needed);
    void refresh_fsf_status();
    FsfConfig current_fsf_config() const;

    QWidget* build_analysis_tab();
    QWidget* build_settings_tab();
    void build_shortcuts();

    void new_game();
    void seek_ply(int ply);
    void rebuild_position();
    void update_board();
    void on_human_move(uint32_t move);
    void apply_move(uint32_t move, bool by_engine);
    void refresh_position();
    bool engine_to_move() const;
    bool in_game() const { return mode_index_ != 0; }
    bool hints_hidden() const;

    void start_search(Purpose purpose, int max_sims, int max_time_ms = 0);
    void stop_search();
    void join_retired();
    void on_snapshot(const SearchResult& r);
    void apply_payload(const SearchResult& r, bool live);
    void resign_game();

    bool is_timed() const;
    int64_t tc_base_ms() const;
    int64_t tc_inc_ms() const;
    int64_t displayed_ms(int side) const;
    void reset_clocks();
    void start_clock_for(int side);
    void stop_clock();
    void update_clock_ui();
    void on_clock_tick();
    void trigger_flag_timeout(int loser_side);
    static int engine_time_budget_ms(int64_t rem_ms, int64_t inc_ms, int plies);

    QMap<int, double> graph_evals() const;
    void update_eval_graph();
    void update_moves_table();
    void update_book();
    void start_archive_load(const QString& dir);
    void open_archive_dialog();
    void open_archive_game(int gid);
    void open_theory_line(const QStringList& moves_uci, int seek_ply, const QString& title);
    void on_analysis_toggled(bool on);
    void on_variant_changed(int index);
    void on_escape();
    void flip_board();
    void show_hint_text(const QString& text, bool strong);

    void choose_net_file();
    void set_net(const QString& path);
    QString convert_pth_to_onnx(const QString& pth_path);
    void download_latest_net();
    void update_net_label();

    std::vector<std::string> collect_extra_cuda_dirs() const;
    QString preferred_cuda_provider_install_dir() const;
    CudaDiagnostics run_cuda_probe(bool force_refresh);
    void refresh_cuda_status(bool force_refresh);
    void open_cuda_setup_dialog(bool allow_suppress);
    void maybe_prompt_cuda_download();

    void load_settings();
    void save_settings();

    BoardWidget* board_ = nullptr;
    EvalBar* eval_bar_ = nullptr;
    AnalysisPanel* panel_ = nullptr;
    EvalGraph* graph_ = nullptr;
    QTableWidget* moves_table_ = nullptr;
    QTabWidget* right_tabs_ = nullptr;
    BookPanel* book_ = nullptr;
    ArchivePanel* archive_ = nullptr;
    TheoryPanel* theory_ = nullptr;
    ArchiveDialog* archive_dialog_ = nullptr;
    ArchiveLoadThread* archive_thread_ = nullptr;
    QLineEdit* archive_path_ = nullptr;
    TrainerTab* trainer_ = nullptr;
    QTabWidget* tabs_ = nullptr;

    QComboBox* variant_ = nullptr;
    QComboBox* engine_combo_ = nullptr;
    QComboBox* mode_ = nullptr;
    QComboBox* time_control_ = nullptr;
    QComboBox* device_ = nullptr;
    QComboBox* device_big_ = nullptr;
    QComboBox* piece_style_combo_ = nullptr;
    QCheckBox* chk_hints_ = nullptr;
    QPushButton* analyze_btn_ = nullptr;
    QPushButton* btn_new_ = nullptr;
    QPushButton* btn_flip_ = nullptr;
    QPushButton* btn_resign_ = nullptr;
    QSpinBox* spin_analysis_ = nullptr;
    QSpinBox* spin_play_ = nullptr;
    QSpinBox* spin_shallow_ = nullptr;
    QSpinBox* spin_cpuct_ = nullptr;
    QSpinBox* spin_contempt_ = nullptr;
    QLabel* net_label_ = nullptr;
    QLabel* backend_label_ = nullptr;
    QLabel* title_label_ = nullptr;
    QLabel* status_ = nullptr;
    QLabel* hint_label_ = nullptr;
    QLineEdit* net_path_ = nullptr;
    QLabel* cuda_status_label_ = nullptr;
    QLineEdit* cuda_dir_edit_ = nullptr;

    // Fairy-Stockfish + NNUE settings widgets
    QLabel* fsf_status_label_ = nullptr;
    QLineEdit* fsf_bin_edit_ = nullptr;
    QLineEdit* fsf_nnue_edit_ = nullptr;
    QPushButton* btn_dl_fsf_bin_ = nullptr;
    QPushButton* btn_dl_fsf_nnue_ = nullptr;
    QPushButton* btn_cancel_fsf_dl_ = nullptr;
    QSpinBox* spin_fsf_threads_ = nullptr;
    QSpinBox* spin_fsf_hash_ = nullptr;
    QSpinBox* spin_fsf_multipv_ = nullptr;
    QSpinBox* spin_fsf_movetime_ = nullptr;
    QSpinBox* spin_fsf_skill_ = nullptr;
    QCheckBox* chk_fsf_limit_elo_ = nullptr;
    QSpinBox* spin_fsf_elo_ = nullptr;

    QFrame* clock_top_frame_ = nullptr;
    QFrame* clock_bot_frame_ = nullptr;
    QLabel* clock_top_side_ = nullptr;
    QLabel* clock_top_time_ = nullptr;
    QLabel* clock_bot_side_ = nullptr;
    QLabel* clock_bot_time_ = nullptr;
    QTimer* clock_timer_ = nullptr;

    Net net_;
    Tree tree_;
    Search* search_ = nullptr;
    std::vector<Search*> retired_;
    FsfEngine* fsf_ = nullptr;
    EngineKind engine_kind_ = EngineKind::NeuralNet;
    QString fsf_bin_path_;
    QString fsf_nnue_path_;
    int fsf_threads_ = 4;
    int fsf_hash_mb_ = 128;
    int fsf_multipv_ = 5;
    int fsf_movetime_ms_ = 800;
    int fsf_skill_ = 20;
    bool fsf_limit_elo_ = false;
    int fsf_elo_ = 2000;
    int piece_style_index_ = 0;  // 0 = Merida (PyChess), 1 = Unicode
    std::chrono::steady_clock::time_point search_started_;
    NetSync* sync_ = nullptr;
    Purpose purpose_ = Purpose::Analysis;

    Engine eng_;
    std::vector<uint32_t> history_;
    int cursor_ = 0;
    QMap<int, double> evals_;          // ply -> White's winrate 0..1
    QMap<int, SearchResult> snapshots_; // ply -> last SearchResult

    bool flipped_ = false;
    bool game_resigned_ = false;
    bool pending_analysis_ = false;
    bool cli_net_set_ = false;
    bool cli_archive_set_ = false;
    bool headless_ = false;
    bool suppress_cuda_prompt_ = false;
    bool cuda_prompted_this_run_ = false;
    bool nvidia_smi_checked_ = false;
    QString cached_nvidia_smi_gpu_;
    QString cached_nvidia_smi_drv_;
    QString cuda_custom_dir_;
    QString net_path_value_;
    QString archive_dir_;
    GameLog game_log_;
    std::string start_fen_;  // empty = Capablanca start position

    bool has_hint_ = false;
    uint32_t hint_move_ = 0;
    double hint_eval_ = 0.5;

    int mode_index_ = 0;  // 0 analysis, 1 play white, 2 play black, 3 selfplay
    int tc_index_ = 0;
    int64_t white_ms_ = 0;
    int64_t black_ms_ = 0;
    bool clock_running_ = false;
    int clock_active_side_ = 0;
    int clock_ply_ = -1;
    std::chrono::steady_clock::time_point clock_turn_start_;
    int flag_loser_ = -1;
    quint64 token_ = 0;
};
