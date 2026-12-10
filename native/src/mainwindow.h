// Main window: board, eval bar, analysis/book/archive, moves table, training, settings.

#pragma once

#include <QMainWindow>
#include <QMap>

#include <chrono>
#include <vector>

#include "engine.h"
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
class TrainerTab;
class QCheckBox;
class QComboBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QSpinBox;
class QTabWidget;
class QTableWidget;

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    MainWindow();
    ~MainWindow() override;

    // Used by CLI flags and the headless screenshot harness.
    void select_tab(int index);
    void select_right_tab(int index);
    void set_variant(int index);
    void set_device_by_name(const QString& dev);
    void open_net_cli(const QString& path);
    void open_archive_cli(const QString& dir);
    void open_pgn(const QString& path = QString());
    void start_training();
    void download_net_now() { download_latest_net(); }
    void set_mode(int index);
    void start_analysis();
    void test_move(const QString& uci);

protected:
    void closeEvent(QCloseEvent*) override;

private:
    enum class Purpose { Analysis, Hint, Compare, Engine };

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

    void start_search(Purpose purpose, int max_sims);
    void stop_search();
    void join_retired();
    void on_snapshot(const SearchResult& r);
    void apply_payload(const SearchResult& r, bool live);
    void resign_game();

    QMap<int, double> graph_evals() const;
    void update_eval_graph();
    void update_moves_table();
    void update_book();
    void start_archive_load(const QString& dir);
    void open_archive_dialog();
    void open_archive_game(int gid);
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
    ArchiveDialog* archive_dialog_ = nullptr;
    ArchiveLoadThread* archive_thread_ = nullptr;
    QLineEdit* archive_path_ = nullptr;
    TrainerTab* trainer_ = nullptr;
    QTabWidget* tabs_ = nullptr;

    QComboBox* variant_ = nullptr;
    QComboBox* mode_ = nullptr;
    QComboBox* device_ = nullptr;
    QComboBox* device_big_ = nullptr;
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

    Net net_;
    Tree tree_;
    Search* search_ = nullptr;
    std::vector<Search*> retired_;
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
    QString net_path_value_;
    QString archive_dir_;
    GameLog game_log_;
    std::string start_fen_;  // empty = Capablanca start position

    bool has_hint_ = false;
    uint32_t hint_move_ = 0;
    double hint_eval_ = 0.5;

    int mode_index_ = 0;  // 0 analysis, 1 play white, 2 play black, 3 selfplay
    quint64 token_ = 0;
};
