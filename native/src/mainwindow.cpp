#include "mainwindow.h"

#include <QAbstractItemView>
#include <QApplication>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QCoreApplication>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFontDatabase>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QKeySequence>
#include <QLabel>
#include <QLineEdit>
#include <QLocale>
#include <QMessageBox>
#include <QProcess>
#include <QPushButton>
#include <QRegularExpression>
#include <QScrollArea>
#include <QSettings>
#include <QShortcut>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QSplitter>
#include <QStandardPaths>
#include <QStatusBar>
#include <QTableWidget>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

#include "analysispanel.h"
#include "archivepanel.h"
#include "boardwidget.h"
#include "cudadialog.h"
#include "evalgraph.h"
#include "netsync.h"
#include "theme.h"
#include "theorypanel.h"
#include "trainertab.h"

namespace {

const QStringList kModes = {"Анализ", "Играть белыми", "Играть чёрными", "Самоигра"};

struct TimeControlDef {
    const char* label;
    int base_sec;
    int inc_sec;
};

constexpr TimeControlDef kTimeControls[] = {
    {"Без времени", 0, 0},
    {"1", 60, 0},
    {"1+1", 60, 1},
    {"2+1", 120, 1},
    {"3", 180, 0},
    {"3+2", 180, 2},
    {"5", 300, 0},
    {"10", 600, 0},
    {"10+5", 600, 5},
    {"15+10", 900, 10},
};
constexpr int kTimeControlCount = static_cast<int>(sizeof(kTimeControls) / sizeof(kTimeControls[0]));

QString format_clock_ms(int64_t ms) {
    if (ms <= 0) return QStringLiteral("00:00");
    if (ms < 20'000) {
        const int tenths = static_cast<int>((ms + 99) / 100);
        return QString("%1.%2").arg(tenths / 10, 2, 10, QChar('0')).arg(tenths % 10);
    }
    const int64_t total_sec = (ms + 999) / 1000;
    const int64_t mins = total_sec / 60;
    const int64_t secs = total_sec % 60;
    return QString("%1:%2").arg(mins, 2, 10, QChar('0')).arg(secs, 2, 10, QChar('0'));
}
const QStringList kDevices = {
    "авто", "видеокарта", "процессор",
    "NPU (авто)", "NPU Intel (OpenVINO)", "NPU AMD (VitisAI)"};
const QStringList kDeviceIds = {"auto", "cuda", "cpu", "npu", "npu-intel", "npu-amd"};

const char* kGothicFen =
    "rnbqckabnr/pppppppppp/10/10/10/10/PPPPPPPPPP/RNBQCKABNR w KQkq - 0 1";

QPushButton* make_button(const QString& text, const QString& tip = {}) {
    auto* b = new QPushButton(text);
    b->setFocusPolicy(Qt::NoFocus);
    if (!tip.isEmpty()) b->setToolTip(tip);
    return b;
}

QFrame* make_vline() {
    auto* ln = new QFrame();
    ln->setFrameShape(QFrame::VLine);
    ln->setObjectName("vline");
    ln->setFixedWidth(9);
    return ln;
}

QString eval_text(double eval_white) {
    const int v = static_cast<int>(std::lround((eval_white - 0.5) * 200.0));
    if (v == 0) return "0";
    return QString("%1%2").arg(v > 0 ? "+" : "").arg(v);
}

QString format_term(int term) {
    switch (term) {
        case 0: return "мат";
        case 1: return "сдача";
        case 2: return "ничья по правилам";
        case 3: return "лимит ходов";
        case 4: return "судья";
        case 5: return "пат";
        case 6: return "50 ходов";
        case 7: return "троекратное повторение";
        case 8: return "недостаток материала";
        default: return "?";
    }
}

}  // namespace

MainWindow::MainWindow() {
    setWindowTitle("Capablanca AI — анализатор");
    resize(1360, 900);
    setMinimumSize(940, 640);

    sync_ = new NetSync(this);
    connect(sync_, &NetSync::status, this, [this](const QString& t) { status_->setText(t); });
    connect(sync_, &NetSync::ready, this, [this](const QString& path) { set_net(path); });
    connect(sync_, &NetSync::app_ready, this, [this](const QString& archive_path) {
#ifdef Q_OS_WIN
        QMessageBox::information(this, "Обновление",
                                 "Архив скачан:\n" + archive_path +
                                     "\nРаспакуйте его в папку с программой.");
#else
        const QString app_dir = QCoreApplication::applicationDirPath();
        const QString exe_path = QCoreApplication::applicationFilePath();
        if (QProcess::startDetached(
                "/bin/sh",
                {"-c", "sleep 0.5 && tar --zstd -xf \"$1\" -C \"$2\" && rm -f \"$1\" && exec \"$3\"",
                 "cb-update", archive_path, app_dir, exe_path})) {
            QCoreApplication::quit();
        } else {
            QMessageBox::warning(this, "Обновление",
                                 "Не удалось запустить распаковку: " + archive_path);
        }
#endif
    });
    connect(sync_, &NetSync::failed, this, [this](const QString& t) {
        status_->setText("Обновление: " + t);
        QMessageBox::warning(this, "Обновление", t);
    });
    connect(sync_, &NetSync::fsf_progress, this, [this](qint64, qint64, const QString& text) {
        status_->setText(text);
        if (btn_cancel_fsf_dl_) btn_cancel_fsf_dl_->setVisible(true);
    });
    connect(sync_, &NetSync::fsf_binary_ready, this, [this](const QString& path) {
        if (btn_cancel_fsf_dl_) btn_cancel_fsf_dl_->setVisible(false);
        fsf_bin_path_ = path;
        if (fsf_bin_edit_) fsf_bin_edit_->setText(path);
        save_settings();
        apply_fsf_settings(true);
    });
    connect(sync_, &NetSync::fsf_nnue_ready, this, [this](const QString& path) {
        if (btn_cancel_fsf_dl_) btn_cancel_fsf_dl_->setVisible(false);
        fsf_nnue_path_ = path;
        if (fsf_nnue_edit_) fsf_nnue_edit_->setText(path);
        save_settings();
        apply_fsf_settings(true);
    });
    connect(sync_, &NetSync::fsf_failed, this, [this](const QString& t) {
        if (btn_cancel_fsf_dl_) btn_cancel_fsf_dl_->setVisible(false);
        status_->setText("Fairy-Stockfish: " + t);
        QMessageBox::warning(this, "Fairy-Stockfish", t);
    });

    fsf_ = new FsfEngine(this);
    connect(fsf_, &FsfEngine::snapshot, this, &MainWindow::on_snapshot);
    connect(fsf_, &FsfEngine::status_changed, this, [this] {
        refresh_fsf_status();
        update_net_label();
    });
    connect(fsf_, &FsfEngine::engine_error, this, [this](const QString& msg) {
        status_->setText(msg);
        refresh_fsf_status();
        update_net_label();
    });

    fsf_threads_ = std::clamp(QThread::idealThreadCount() / 2, 1, 8);

    tabs_ = new QTabWidget();
    tabs_->addTab(build_analysis_tab(), "Анализ");
    trainer_ = new TrainerTab();
    tabs_->addTab(trainer_, "Тренировка");
    tabs_->addTab(build_settings_tab(), "Настройки");
    setCentralWidget(tabs_);

    status_ = new QLabel("Загрузите сеть (.onnx или .pth), чтобы включить анализ.");
    statusBar()->addWidget(status_, 1);
    net_label_ = new QLabel("сеть не загружена");
    net_label_->setStyleSheet(QString("color: %1; padding: 0 6px;").arg(theme::FG_DIM));
    statusBar()->addPermanentWidget(net_label_);

    clock_timer_ = new QTimer(this);
    clock_timer_->setInterval(100);
    connect(clock_timer_, &QTimer::timeout, this, &MainWindow::on_clock_tick);

    build_shortcuts();
    load_settings();
    if (variant_ && variant_->currentIndex() != (start_fen_.empty() ? 0 : 1)) {
        QSignalBlocker block(variant_);
        variant_->setCurrentIndex(start_fen_.empty() ? 0 : 1);
    }
    if (theory_) theory_->set_variant(!start_fen_.empty());
    if (board_) {
        board_->set_piece_style(piece_style_index_ == 1 ? BoardWidget::PieceStyle::Unicode
                                                        : BoardWidget::PieceStyle::Merida);
    }
    if (fsf_bin_path_.isEmpty() || !QFileInfo::exists(fsf_bin_path_)) {
        fsf_bin_path_ = FsfEngine::detect_binary();
        if (fsf_bin_edit_) fsf_bin_edit_->setText(fsf_bin_path_);
    }
    if (fsf_nnue_path_.isEmpty() || !QFileInfo::exists(fsf_nnue_path_)) {
        fsf_nnue_path_ = FsfEngine::detect_nnue();
        if (fsf_nnue_edit_) fsf_nnue_edit_->setText(fsf_nnue_path_);
    }
    refresh_fsf_status();
    refresh_cuda_status(false);
    new_game();

    // Load network and archive after the first paint unless overridden by CLI.
    QTimer::singleShot(50, this, [this] {
        if (use_fsf()) {
            ensure_fsf_started(false);
            update_net_label();
            if (pending_analysis_ && !in_game() && active_engine_ready()) {
                pending_analysis_ = false;
                analyze_btn_->setChecked(true);
                analyze_btn_->setText("⏸ Стоп");
                refresh_position();
            }
        }
        if (cli_net_set_) return;
        const QString bundled = NetSync::bundled_net();
        if (!bundled.isEmpty()) {
            set_net(bundled);
            return;
        }
        if (!net_path_value_.isEmpty() && QFileInfo::exists(net_path_value_)) {
            set_net(net_path_value_);
            return;
        }
        if (!use_fsf()) {
            status_->setText("Сеть не загружена — кнопка «Сеть…», вкладка «Настройки» или выберите Stockfish");
            QTimer::singleShot(450, this, &MainWindow::maybe_prompt_cuda_download);
        }
    });

    QTimer::singleShot(350, this, [this] {
        if (cli_archive_set_) return;
        if (!archive_dir_.isEmpty() && QFileInfo(archive_dir_).isDir()) {
            start_archive_load(archive_dir_);
            return;
        }
        const QString app = QCoreApplication::applicationDirPath();
        const QString want = start_fen_.empty() ? "archive" : "archive_gothic";
        for (const QString& rel :
             {want, "../" + want, "../python_src/" + want, "../../python_src/" + want}) {
            const QString cand = QDir::cleanPath(app + "/" + rel);
            if (QFileInfo(cand).isDir()) {
                start_archive_load(cand);
                return;
            }
        }
    });

    board_->setFocus();
}

MainWindow::~MainWindow() {
    stop_search();
    join_retired();
    if (fsf_) fsf_->shutdown();
}

void MainWindow::select_tab(int index) {
    if (tabs_ && index >= 0 && index < tabs_->count()) tabs_->setCurrentIndex(index);
}

void MainWindow::select_right_tab(int index) {
    if (right_tabs_ && index >= 0 && index < right_tabs_->count())
        right_tabs_->setCurrentIndex(index);
}

void MainWindow::set_variant(int index) {
    if (variant_) variant_->setCurrentIndex(index);
}

void MainWindow::set_engine_by_name(const QString& name) {
    const int idx = (name == "stockfish" || name == "fsf" || name == "sf") ? 1 : 0;
    if (engine_combo_) engine_combo_->setCurrentIndex(idx);
}

void MainWindow::set_pieces_by_name(const QString& name) {
    const int idx = (name == "unicode" || name == "classic") ? 1 : 0;
    piece_style_index_ = idx;
    if (piece_style_combo_) {
        QSignalBlocker b(piece_style_combo_);
        piece_style_combo_->setCurrentIndex(idx);
    }
    if (board_) {
        board_->set_piece_style(idx == 1 ? BoardWidget::PieceStyle::Unicode
                                         : BoardWidget::PieceStyle::Merida);
    }
}

void MainWindow::set_device_by_name(const QString& dev) {
    const int idx = kDeviceIds.indexOf(dev.toLower());
    if (idx >= 0 && device_) device_->setCurrentIndex(idx);
}

void MainWindow::open_net_cli(const QString& path) {
    cli_net_set_ = true;
    set_net(path);
}

void MainWindow::open_archive_cli(const QString& dir) {
    cli_archive_set_ = true;
    start_archive_load(dir);
}

void MainWindow::set_mode(int index) { mode_->setCurrentIndex(index); }

void MainWindow::test_move(const QString& uci) {
    if (uci.size() < 4) return;
    auto sq = [](QChar file, QChar rank) {
        return (rank.digitValue() - 1) * 10 + (file.unicode() - 'a');
    };
    const uint32_t promo = uci.size() > 4 ? promo_from_char(uci[4].toLatin1()) : 0;
    const uint32_t m = make_move(sq(uci[0], uci[1]), sq(uci[2], uci[3]), promo);
    on_human_move(m);
}

void MainWindow::start_analysis() {
    analyze_btn_->setChecked(true);
    if (!active_engine_ready()) {
        if (use_fsf() && ensure_fsf_started(false)) {
            on_analysis_toggled(true);
            return;
        }
        pending_analysis_ = true;
        return;
    }
    on_analysis_toggled(true);
}

void MainWindow::start_training() {
    select_tab(1);
    trainer_->start_now();
}

void MainWindow::closeEvent(QCloseEvent* ev) {
    stop_search();
    join_retired();
    if (fsf_) fsf_->shutdown();
    if (archive_thread_) {
        archive_thread_->disconnect();
        delete archive_thread_;
        archive_thread_ = nullptr;
    }
    trainer_->save_settings();
    save_settings();
    QMainWindow::closeEvent(ev);
}

// ─────────────────────────────── Layout ───────────────────────────────────

QWidget* MainWindow::build_analysis_tab() {
    auto* page = new QWidget();
    auto* lay = new QVBoxLayout(page);
    lay->setContentsMargins(8, 8, 8, 4);
    lay->setSpacing(8);

    auto* bar = new QFrame();
    bar->setObjectName("toolbar");
    auto* bar_lay = new QVBoxLayout(bar);
    bar_lay->setContentsMargins(8, 6, 8, 6);
    bar_lay->setSpacing(6);

    auto* row = new QHBoxLayout();
    row->setContentsMargins(0, 0, 0, 0);
    row->setSpacing(6);

    variant_ = new QComboBox();
    variant_->addItems({"Капабланка", "Готические"});
    variant_->setToolTip("Вариант: стартовая расстановка и архив партий");
    variant_->setFocusPolicy(Qt::NoFocus);
    row->addWidget(variant_);

    engine_combo_ = new QComboBox();
    engine_combo_->addItems({"Нейросеть (ONNX)", "Stockfish (NNUE)"});
    engine_combo_->setToolTip("Движок для анализа и игры: своя нейросеть ONNX или Fairy-Stockfish 14 LB + NNUE");
    engine_combo_->setFocusPolicy(Qt::NoFocus);
    row->addWidget(engine_combo_);
    row->addWidget(make_vline());

    auto* btn_net = make_button("Сеть…", "Загрузить сеть: .onnx или чекпоинт .pth (Ctrl+L)");
    row->addWidget(btn_net);
    auto* btn_open = make_button("Открыть партию…", "PGN или текст с ходами вида e2e4 (Ctrl+O)");
    row->addWidget(btn_open);
    auto* btn_arch = make_button("Архив…", "Партии из архива самоигры (Ctrl+B)");
    row->addWidget(btn_arch);
    row->addWidget(make_vline());

    mode_ = new QComboBox();
    mode_->addItems(kModes);
    mode_->setFocusPolicy(Qt::NoFocus);
    mode_->setToolTip("Анализ — свободный разбор; в режимах игры сеть отвечает сама");
    row->addWidget(mode_);

    time_control_ = new QComboBox();
    for (const auto& tc : kTimeControls) time_control_->addItem(QString::fromUtf8(tc.label));
    time_control_->setFocusPolicy(Qt::NoFocus);
    time_control_->setToolTip("Контроль времени в партии (минуты + добавка в секундах)");
    row->addWidget(time_control_);

    analyze_btn_ = make_button("▶ Анализ", "Запустить или остановить анализ (Пробел)");
    analyze_btn_->setObjectName("primary");
    analyze_btn_->setCheckable(true);
    analyze_btn_->setMinimumWidth(110);
    row->addWidget(analyze_btn_);

    btn_new_ = make_button("Новая", "Новая партия (Ctrl+N)");
    row->addWidget(btn_new_);
    btn_flip_ = make_button("⇅ Перевернуть", "Перевернуть доску (F)");
    row->addWidget(btn_flip_);
    btn_resign_ = make_button("Сдаться", "Признать поражение в текущей партии");
    row->addWidget(btn_resign_);
    row->addStretch();

    title_label_ = new QLabel("");
    title_label_->setStyleSheet(QString("color: %1;").arg(theme::FG_DIM));
    row->addWidget(title_label_);
    bar_lay->addLayout(row);

    auto* row2 = new QHBoxLayout();
    row2->setContentsMargins(0, 0, 0, 0);
    row2->setSpacing(6);

    auto spin = [&](const QString& label, const QString& tip, int lo, int hi, int step, int val,
                    const QString& suffix = {}, const QString& special = {}) {
        auto* l = new QLabel(label);
        l->setToolTip(tip);
        auto* s = new QSpinBox();
        s->setRange(lo, hi);
        s->setSingleStep(step);
        s->setValue(val);
        s->setToolTip(tip);
        s->setKeyboardTracking(false);
        s->setGroupSeparatorShown(hi > 100'000);
        if (!suffix.isEmpty()) s->setSuffix(suffix);
        if (!special.isEmpty()) s->setSpecialValueText(special);
        connect(s, &QSpinBox::editingFinished, this, [this] { board_->setFocus(); });
        row2->addWidget(l);
        row2->addWidget(s);
        return s;
    };

    spin_analysis_ = spin("Лимит анализа", "Узлов на позицию в режиме анализа; ∞ — пока не остановите",
                          0, 50'000'000, 2000, 0, {}, "∞");
    spin_play_ = spin("Узлов на ход", "Сколько узлов сеть думает над своим ходом в режимах игры",
                      50, 10'000'000, 200, 1200);
    spin_shallow_ = spin("Тихий счёт", "Лёгкий поиск для оценки твоего хода при скрытых подсказках",
                         20, 20000, 20, 240);
    row2->addWidget(make_vline());
    spin_cpuct_ = spin("c_puct", "Коэффициент исследования поиска, в тысячных",
                       500, 5000, 100, 1000, "‰");
    spin_contempt_ = spin("Contempt", "Штраф за ничьи в поиске: плюс — ничья хуже для ходящего",
                          -100, 100, 5, 0, "%");
    row2->addWidget(make_vline());
    row2->addWidget(new QLabel("Считать на"));
    device_ = new QComboBox();
    device_->addItems(kDevices);
    device_->setToolTip("Где считать сеть. Авто: CUDA → Intel/AMD NPU → CPU");
    device_->setFocusPolicy(Qt::NoFocus);
    row2->addWidget(device_);
    backend_label_ = new QLabel("—");
    backend_label_->setStyleSheet(QString("color: %1;").arg(theme::FG_DIM));
    backend_label_->setToolTip("Фактически используемое устройство для расчёта сети");
    row2->addWidget(backend_label_);
    row2->addWidget(make_vline());

    chk_hints_ = new QCheckBox("Подсказки на моём ходу");
    chk_hints_->setFocusPolicy(Qt::NoFocus);
    chk_hints_->setToolTip("В режиме игры показывать живой анализ, когда ходите вы");
    chk_hints_->setChecked(true);
    row2->addWidget(chk_hints_);
    row2->addStretch();
    bar_lay->addLayout(row2);
    lay->addWidget(bar);

    eval_bar_ = new EvalBar();
    board_ = new BoardWidget();

    auto* board_row = new QHBoxLayout();
    board_row->setContentsMargins(0, 0, 0, 0);
    board_row->setSpacing(6);
    board_row->addWidget(eval_bar_);
    board_row->addWidget(board_, 1);

    hint_label_ = new QLabel();
    hint_label_->setWordWrap(true);
    hint_label_->setStyleSheet(QString("color: %1; padding: 2px 4px;").arg(theme::FG_DIM));
    hint_label_->setVisible(false);

    graph_ = new EvalGraph();

    auto make_clock_bar = [&](QLabel*& side_lbl, QLabel*& time_lbl) {
        auto* frame = new QFrame();
        frame->setObjectName("toolbar");
        auto* hl = new QHBoxLayout(frame);
        hl->setContentsMargins(10, 4, 10, 4);
        side_lbl = new QLabel();
        time_lbl = new QLabel("00:00");
        QFont f = QFontDatabase::systemFont(QFontDatabase::FixedFont);
        f.setBold(true);
        f.setPointSize(13);
        time_lbl->setFont(f);
        hl->addWidget(side_lbl);
        hl->addStretch();
        hl->addWidget(time_lbl);
        frame->setVisible(false);
        return frame;
    };
    clock_top_frame_ = make_clock_bar(clock_top_side_, clock_top_time_);
    clock_bot_frame_ = make_clock_bar(clock_bot_side_, clock_bot_time_);

    auto* left = new QWidget();
    auto* left_lay = new QVBoxLayout(left);
    left_lay->setContentsMargins(0, 0, 0, 0);
    left_lay->setSpacing(6);
    left_lay->addWidget(clock_top_frame_);
    left_lay->addLayout(board_row, 1);
    left_lay->addWidget(clock_bot_frame_);
    left_lay->addWidget(hint_label_);
    left_lay->addWidget(graph_);

    panel_ = new AnalysisPanel();
    book_ = new BookPanel();
    archive_ = new ArchivePanel();
    theory_ = new TheoryPanel();

    right_tabs_ = new QTabWidget();
    right_tabs_->setFocusPolicy(Qt::NoFocus);
    right_tabs_->addTab(panel_, "Анализ");
    right_tabs_->addTab(book_, "Книга");
    right_tabs_->addTab(archive_, "Архив");
    right_tabs_->addTab(theory_, "Теория");

    moves_table_ = new QTableWidget(0, 5);
    moves_table_->setHorizontalHeaderLabels({"", "Ход", "Белые", "Лучший", "Узлы"});
    moves_table_->horizontalHeaderItem(2)->setToolTip("Ожидаемый счёт белых после хода");
    moves_table_->horizontalHeaderItem(3)->setToolTip(
        "Лучший ход по анализу позиции перед ходом; оранжевым — сыграно другое");
    moves_table_->verticalHeader()->setVisible(false);
    moves_table_->verticalHeader()->setDefaultSectionSize(22);
    moves_table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    moves_table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    moves_table_->setSelectionMode(QAbstractItemView::SingleSelection);
    moves_table_->setFocusPolicy(Qt::NoFocus);
    moves_table_->setShowGrid(false);
    auto* hh = moves_table_->horizontalHeader();
    hh->setSectionResizeMode(0, QHeaderView::ResizeToContents);
    hh->setSectionResizeMode(1, QHeaderView::Stretch);
    hh->setSectionResizeMode(2, QHeaderView::ResizeToContents);
    hh->setSectionResizeMode(3, QHeaderView::Stretch);
    hh->setSectionResizeMode(4, QHeaderView::ResizeToContents);

    auto* nav = new QHBoxLayout();
    nav->setSpacing(4);
    auto* b_first = make_button("⏮", "В начало (Home)");
    auto* b_prev = make_button("◀", "Назад (←, колесо вверх)");
    auto* b_next = make_button("▶", "Вперёд (→, колесо вниз)");
    auto* b_last = make_button("⏭", "В конец (End)");
    nav->addWidget(b_first);
    nav->addWidget(b_prev);
    nav->addWidget(b_next);
    nav->addWidget(b_last);

    auto* moves_box = new QWidget();
    auto* moves_lay = new QVBoxLayout(moves_box);
    moves_lay->setContentsMargins(0, 0, 0, 0);
    moves_lay->setSpacing(4);
    auto* moves_head = new QLabel("Ходы партии");
    moves_head->setObjectName("sectionTitle");
    moves_lay->addWidget(moves_head);
    moves_lay->addWidget(moves_table_, 1);
    moves_lay->addLayout(nav);

    auto* right = new QSplitter(Qt::Vertical);
    right->setChildrenCollapsible(false);
    right->addWidget(right_tabs_);
    right->addWidget(moves_box);
    right->setStretchFactor(0, 3);
    right->setStretchFactor(1, 2);
    right->setSizes({480, 320});
    right->setMinimumWidth(330);
    right->setMaximumWidth(500);

    auto* split = new QSplitter(Qt::Horizontal);
    split->setChildrenCollapsible(false);
    split->addWidget(left);
    split->addWidget(right);
    split->setStretchFactor(0, 1);
    split->setStretchFactor(1, 0);
    split->setSizes({960, 380});
    lay->addWidget(split, 1);

    connect(board_, &BoardWidget::move_chosen, this, &MainWindow::on_human_move);
    connect(board_, &BoardWidget::wheel_step, this,
            [this](int delta) { seek_ply(cursor_ + delta); });
    connect(graph_, &EvalGraph::seek, this, &MainWindow::seek_ply);
    connect(moves_table_, &QTableWidget::cellClicked, this,
            [this](int r, int) { seek_ply(r + 1); });
    connect(b_first, &QPushButton::clicked, this, [this] { seek_ply(0); });
    connect(b_prev, &QPushButton::clicked, this, [this] { seek_ply(cursor_ - 1); });
    connect(b_next, &QPushButton::clicked, this, [this] { seek_ply(cursor_ + 1); });
    connect(b_last, &QPushButton::clicked, this,
            [this] { seek_ply(static_cast<int>(history_.size())); });

    connect(panel_, &AnalysisPanel::move_activated, this, &MainWindow::on_human_move);
    connect(panel_, &AnalysisPanel::hover_pv, board_, &BoardWidget::set_preview);
    connect(book_, &BookPanel::move_activated, this, &MainWindow::on_human_move);
    connect(archive_, &ArchivePanel::game_chosen, this, &MainWindow::open_archive_game);
    connect(theory_, &TheoryPanel::open_line_requested, this, &MainWindow::open_theory_line);

    connect(btn_net, &QPushButton::clicked, this, &MainWindow::choose_net_file);
    connect(btn_open, &QPushButton::clicked, this, [this] { open_pgn(); });
    connect(btn_arch, &QPushButton::clicked, this, &MainWindow::open_archive_dialog);
    connect(btn_new_, &QPushButton::clicked, this, &MainWindow::new_game);
    connect(btn_flip_, &QPushButton::clicked, this, &MainWindow::flip_board);
    connect(btn_resign_, &QPushButton::clicked, this, &MainWindow::resign_game);
    connect(analyze_btn_, &QPushButton::clicked, this,
            [this](bool on) { on_analysis_toggled(on); });
    connect(variant_, &QComboBox::currentIndexChanged, this, &MainWindow::on_variant_changed);
    connect(engine_combo_, &QComboBox::currentIndexChanged, this, &MainWindow::on_engine_changed);
    connect(mode_, &QComboBox::currentIndexChanged, this, [this](int idx) {
        mode_index_ = idx;
        stop_search();
        if (idx != 0) analyze_btn_->setChecked(false);
        analyze_btn_->setText(analyze_btn_->isChecked() ? "⏸ Стоп" : "▶ Анализ");
        has_hint_ = false;
        game_resigned_ = false;
        reset_clocks();
        board_->set_arrows({});
        board_->clear_selection();
        hint_label_->setVisible(idx != 0);
        refresh_position();
    });
    connect(time_control_, &QComboBox::currentIndexChanged, this, [this](int idx) {
        tc_index_ = std::clamp(idx, 0, kTimeControlCount - 1);
        reset_clocks();
        save_settings();
        if (in_game()) {
            new_game();
        } else {
            update_clock_ui();
        }
    });
    connect(device_, &QComboBox::currentIndexChanged, this, [this](int idx) {
        if (device_big_ && device_big_->currentIndex() != idx) {
            QSignalBlocker b(device_big_);
            device_big_->setCurrentIndex(idx);
        }
        if (!net_path_value_.isEmpty() && QFileInfo::exists(net_path_value_))
            set_net(net_path_value_);
    });
    connect(chk_hints_, &QCheckBox::toggled, this, [this](bool) {
        if (in_game()) refresh_position();
    });
    connect(spin_cpuct_, &QSpinBox::valueChanged, this, [this](int) {
        if (search_) refresh_position();
    });
    connect(spin_contempt_, &QSpinBox::valueChanged, this, [this](int) {
        if (search_) refresh_position();
    });

    return page;
}

QWidget* MainWindow::build_settings_tab() {
    auto* outer = new QScrollArea();
    outer->setWidgetResizable(true);
    outer->setFrameShape(QFrame::NoFrame);

    auto* page = new QWidget();
    auto* lay = new QVBoxLayout(page);
    lay->setContentsMargins(10, 10, 10, 10);
    lay->setSpacing(10);

    auto* net_box = new QGroupBox("Нейросеть (ONNX / PyTorch)");
    auto* fl = new QFormLayout(net_box);
    net_path_ = new QLineEdit();
    net_path_->setPlaceholderText("путь к .onnx или .pth");
    auto* path_row = new QWidget();
    auto* path_lay = new QHBoxLayout(path_row);
    path_lay->setContentsMargins(0, 0, 0, 0);
    path_lay->addWidget(net_path_, 1);
    auto* browse = make_button("Обзор…");
    path_lay->addWidget(browse);
    auto* load = make_button("Загрузить");
    load->setObjectName("primary");
    path_lay->addWidget(load);
    fl->addRow("Файл сети", path_row);

    auto* github_row = new QWidget();
    auto* gl = new QHBoxLayout(github_row);
    gl->setContentsMargins(0, 0, 0, 0);
    auto* dl = make_button("Скачать последнюю сеть");
    dl->setObjectName("primary");
    gl->addWidget(dl);
    auto* upd = make_button("Обновить приложение");
    gl->addWidget(upd);
    gl->addStretch();
    fl->addRow("GitHub", github_row);
    lay->addWidget(net_box);

    // Fairy-Stockfish + NNUE
    auto* fsf_box = new QGroupBox("Fairy-Stockfish 14 LB + NNUE");
    auto* fsf_fl = new QFormLayout(fsf_box);

    fsf_status_label_ = new QLabel("проверяю Fairy-Stockfish…");
    fsf_status_label_->setWordWrap(true);
    fsf_status_label_->setTextFormat(Qt::RichText);
    fsf_fl->addRow("Статус", fsf_status_label_);

    auto* fsf_bin_row = new QWidget();
    auto* fsf_bin_lay = new QHBoxLayout(fsf_bin_row);
    fsf_bin_lay->setContentsMargins(0, 0, 0, 0);
    fsf_bin_lay->setSpacing(6);
    fsf_bin_edit_ = new QLineEdit();
    fsf_bin_edit_->setPlaceholderText("путь к fairy-stockfish-largeboard");
    auto* btn_fsf_bin_browse = make_button("Обзор…");
    auto* btn_fsf_bin_load = make_button("Применить");
    btn_dl_fsf_bin_ = make_button("Скачать FSF 14 LB");
    btn_dl_fsf_bin_->setObjectName("primary");
    fsf_bin_lay->addWidget(fsf_bin_edit_, 1);
    fsf_bin_lay->addWidget(btn_fsf_bin_browse);
    fsf_bin_lay->addWidget(btn_fsf_bin_load);
    fsf_bin_lay->addWidget(btn_dl_fsf_bin_);
    fsf_fl->addRow("Бинарник FSF", fsf_bin_row);

    auto* fsf_nnue_row = new QWidget();
    auto* fsf_nnue_lay = new QHBoxLayout(fsf_nnue_row);
    fsf_nnue_lay->setContentsMargins(0, 0, 0, 0);
    fsf_nnue_lay->setSpacing(6);
    fsf_nnue_edit_ = new QLineEdit();
    fsf_nnue_edit_->setPlaceholderText("путь к capablanca-bb644ef32758.nnue (работает и для Готических)");
    auto* btn_fsf_nnue_browse = make_button("Обзор…");
    auto* btn_fsf_nnue_clear = make_button("Сброс");
    btn_dl_fsf_nnue_ = make_button("Скачать NNUE (97 МБ)");
    btn_dl_fsf_nnue_->setObjectName("primary");
    btn_cancel_fsf_dl_ = make_button("Отмена");
    btn_cancel_fsf_dl_->setVisible(false);
    fsf_nnue_lay->addWidget(fsf_nnue_edit_, 1);
    fsf_nnue_lay->addWidget(btn_fsf_nnue_browse);
    fsf_nnue_lay->addWidget(btn_fsf_nnue_clear);
    fsf_nnue_lay->addWidget(btn_dl_fsf_nnue_);
    fsf_nnue_lay->addWidget(btn_cancel_fsf_dl_);
    fsf_fl->addRow("Сеть NNUE", fsf_nnue_row);

    auto* fsf_opts_row = new QWidget();
    auto* fsf_opts_lay = new QHBoxLayout(fsf_opts_row);
    fsf_opts_lay->setContentsMargins(0, 0, 0, 0);
    fsf_opts_lay->setSpacing(8);

    spin_fsf_threads_ = new QSpinBox();
    spin_fsf_threads_->setRange(1, 64);
    spin_fsf_threads_->setValue(fsf_threads_);
    spin_fsf_hash_ = new QSpinBox();
    spin_fsf_hash_->setRange(16, 4096);
    spin_fsf_hash_->setSingleStep(32);
    spin_fsf_hash_->setSuffix(" МБ");
    spin_fsf_hash_->setValue(fsf_hash_mb_);
    spin_fsf_multipv_ = new QSpinBox();
    spin_fsf_multipv_->setRange(1, 10);
    spin_fsf_multipv_->setValue(fsf_multipv_);
    spin_fsf_movetime_ = new QSpinBox();
    spin_fsf_movetime_->setRange(50, 30000);
    spin_fsf_movetime_->setSingleStep(100);
    spin_fsf_movetime_->setSuffix(" мс");
    spin_fsf_movetime_->setValue(fsf_movetime_ms_);

    fsf_opts_lay->addWidget(new QLabel("Потоки:"));
    fsf_opts_lay->addWidget(spin_fsf_threads_);
    fsf_opts_lay->addWidget(new QLabel("Hash:"));
    fsf_opts_lay->addWidget(spin_fsf_hash_);
    fsf_opts_lay->addWidget(new QLabel("Линий (MultiPV):"));
    fsf_opts_lay->addWidget(spin_fsf_multipv_);
    fsf_opts_lay->addWidget(new QLabel("Время хода в игре:"));
    fsf_opts_lay->addWidget(spin_fsf_movetime_);
    fsf_opts_lay->addStretch();
    fsf_fl->addRow("Параметры", fsf_opts_row);

    auto* fsf_str_row = new QWidget();
    auto* fsf_str_lay = new QHBoxLayout(fsf_str_row);
    fsf_str_lay->setContentsMargins(0, 0, 0, 0);
    fsf_str_lay->setSpacing(8);
    spin_fsf_skill_ = new QSpinBox();
    spin_fsf_skill_->setRange(-20, 20);
    spin_fsf_skill_->setValue(fsf_skill_);
    spin_fsf_skill_->setToolTip("Skill Level (-20..20, 20 = полная сила; действует в режимах игры)");
    chk_fsf_limit_elo_ = new QCheckBox("Ограничить Elo:");
    chk_fsf_limit_elo_->setChecked(fsf_limit_elo_);
    spin_fsf_elo_ = new QSpinBox();
    spin_fsf_elo_->setRange(500, 2850);
    spin_fsf_elo_->setSingleStep(50);
    spin_fsf_elo_->setValue(fsf_elo_);
    spin_fsf_elo_->setEnabled(fsf_limit_elo_);
    fsf_str_lay->addWidget(new QLabel("Skill Level:"));
    fsf_str_lay->addWidget(spin_fsf_skill_);
    fsf_str_lay->addWidget(chk_fsf_limit_elo_);
    fsf_str_lay->addWidget(spin_fsf_elo_);
    fsf_str_lay->addStretch();
    fsf_fl->addRow("Сила в игре", fsf_str_row);
    lay->addWidget(fsf_box);

    // Appearance / Piece Set
    auto* ui_box = new QGroupBox("Доска и фигуры");
    auto* ui_fl = new QFormLayout(ui_box);
    piece_style_combo_ = new QComboBox();
    piece_style_combo_->addItems({"Merida (PyChess SVG)", "Классические (Unicode)"});
    piece_style_combo_->setToolTip("Стиль фигур на доске (включая Архиепископа и Канцлера)");
    ui_fl->addRow("Стиль фигур", piece_style_combo_);
    lay->addWidget(ui_box);

    auto* ar_box = new QGroupBox("Архив самоигры");
    auto* ar_lay = new QHBoxLayout(ar_box);
    ar_lay->setContentsMargins(8, 6, 8, 6);
    archive_path_ = new QLineEdit();
    archive_path_->setPlaceholderText("каталог archive из python_src");
    ar_lay->addWidget(archive_path_, 1);
    auto* ar_browse = make_button("Обзор…");
    ar_lay->addWidget(ar_browse);
    auto* ar_load = make_button("Загрузить");
    ar_load->setObjectName("primary");
    ar_lay->addWidget(ar_load);
    lay->addWidget(ar_box);

    auto* dev_box = new QGroupBox("Счёт и ускорение CUDA");
    auto* dl2 = new QFormLayout(dev_box);
    device_big_ = new QComboBox();
    device_big_->addItems(kDevices);
    dl2->addRow("Устройство", device_big_);

    cuda_status_label_ = new QLabel("проверяю CUDA…");
    cuda_status_label_->setWordWrap(true);
    cuda_status_label_->setTextFormat(Qt::RichText);
    dl2->addRow("CUDA (GPU)", cuda_status_label_);

    auto* cuda_btns_row = new QWidget();
    auto* cbl = new QHBoxLayout(cuda_btns_row);
    cbl->setContentsMargins(0, 0, 0, 0);
    cbl->setSpacing(6);
    auto* btn_find_cuda = make_button("Найти CUDA", "Просканировать систему, CUDA_PATH, venv и локальный кеш");
    auto* btn_dl_cuda = make_button("Скачать / настроить CUDA…",
                                    "Показать диагностику, скачать ORT CUDA-провайдер и ссылки на CUDA 12 / cuDNN 9");
    btn_dl_cuda->setObjectName("primary");
    cbl->addWidget(btn_find_cuda);
    cbl->addWidget(btn_dl_cuda);
    cbl->addStretch();
    dl2->addRow("", cuda_btns_row);

    auto* cuda_dir_row = new QWidget();
    auto* cdl = new QHBoxLayout(cuda_dir_row);
    cdl->setContentsMargins(0, 0, 0, 0);
    cdl->setSpacing(6);
    cuda_dir_edit_ = new QLineEdit();
    cuda_dir_edit_->setPlaceholderText("необязательно: папка с CUDA 12 / cuDNN 9 или venv");
    auto* btn_cuda_browse = make_button("Обзор…");
    auto* btn_cuda_clear = make_button("Сброс");
    cdl->addWidget(cuda_dir_edit_, 1);
    cdl->addWidget(btn_cuda_browse);
    cdl->addWidget(btn_cuda_clear);
    dl2->addRow("Папка CUDA", cuda_dir_row);

    lay->addWidget(dev_box);

    auto* hint = new QLabel(
        "Сеть — это опубликованный .onnx из релизов проекта. Кнопка «Скачать последнюю» берёт "
        "самый свежий релиз, проверяет SHA256 и кладёт файл в локальный каталог данных.\n"
        "Чекпоинт .pth конвертируется в .onnx через export_onnx.py (если в настройках "
        "вкладки «Тренировка» указан Python с PyTorch).");
    hint->setWordWrap(true);
    hint->setStyleSheet(QString("color: %1;").arg(theme::FG_DIM));
    lay->addWidget(hint);
    lay->addStretch();

    connect(browse, &QPushButton::clicked, this, [this] {
        const QString path = QFileDialog::getOpenFileName(
            this, "Выберите сеть", QString(),
            "Сеть (*.onnx *.pth);;ONNX-модель (*.onnx);;Чекпоинт PyTorch (*.pth)");
        if (!path.isEmpty()) net_path_->setText(path);
    });
    connect(load, &QPushButton::clicked, this, [this] {
        if (QFileInfo::exists(net_path_->text().trimmed())) set_net(net_path_->text().trimmed());
    });
    connect(dl, &QPushButton::clicked, this, &MainWindow::download_latest_net);
    connect(upd, &QPushButton::clicked, this, [this] {
        status_->setText("Проверяю обновление приложения…");
        sync_->fetch_app_update();
    });
    connect(device_big_, &QComboBox::currentIndexChanged, this,
            [this](int idx) { device_->setCurrentIndex(idx); });
    connect(btn_find_cuda, &QPushButton::clicked, this, [this] {
        cuda_custom_dir_ = cuda_dir_edit_->text().trimmed();
        save_settings();
        const CudaDiagnostics diag = run_cuda_probe(true);
        refresh_cuda_status(false);
        if (diag.ready()) {
            status_->setText("CUDA найдена и готова к работе.");
            if (!net_path_value_.isEmpty() && QFileInfo::exists(net_path_value_) && !net_.on_gpu()) {
                const QString dev = kDeviceIds.value(device_->currentIndex(), "auto");
                if (dev == "auto" || dev == "cuda") {
                    set_net(net_path_value_);
                }
            }
        } else {
            open_cuda_setup_dialog(false);
        }
    });
    connect(btn_dl_cuda, &QPushButton::clicked, this,
            [this] { open_cuda_setup_dialog(false); });
    connect(btn_cuda_browse, &QPushButton::clicked, this, [this] {
        const QString dir = QFileDialog::getExistingDirectory(
            this, "Папка с библиотеками CUDA 12 / cuDNN 9 / venv");
        if (!dir.isEmpty()) {
            cuda_dir_edit_->setText(dir);
            cuda_custom_dir_ = dir;
            save_settings();
            refresh_cuda_status(true);
        }
    });
    connect(btn_cuda_clear, &QPushButton::clicked, this, [this] {
        cuda_dir_edit_->clear();
        cuda_custom_dir_.clear();
        save_settings();
        refresh_cuda_status(true);
    });
    connect(cuda_dir_edit_, &QLineEdit::editingFinished, this, [this] {
        const QString dir = cuda_dir_edit_->text().trimmed();
        if (dir != cuda_custom_dir_) {
            cuda_custom_dir_ = dir;
            save_settings();
            refresh_cuda_status(true);
        }
    });
    connect(ar_browse, &QPushButton::clicked, this, [this] {
        const QString path = QFileDialog::getExistingDirectory(this, "Каталог архива");
        if (!path.isEmpty()) archive_path_->setText(path);
    });
    connect(ar_load, &QPushButton::clicked, this, [this] {
        start_archive_load(archive_path_->text().trimmed());
    });

    connect(btn_fsf_bin_browse, &QPushButton::clicked, this, [this] {
        const QString path = QFileDialog::getOpenFileName(this, "Выберите бинарник Fairy-Stockfish");
        if (!path.isEmpty()) {
            fsf_bin_edit_->setText(path);
            fsf_bin_path_ = path;
            save_settings();
            apply_fsf_settings(true);
        }
    });
    connect(btn_fsf_bin_load, &QPushButton::clicked, this, [this] {
        fsf_bin_path_ = fsf_bin_edit_->text().trimmed();
        fsf_nnue_path_ = fsf_nnue_edit_->text().trimmed();
        save_settings();
        apply_fsf_settings(true);
    });
    connect(btn_dl_fsf_bin_, &QPushButton::clicked, this, [this] { sync_->fetch_fsf_binary(); });
    connect(btn_fsf_nnue_browse, &QPushButton::clicked, this, [this] {
        const QString path = QFileDialog::getOpenFileName(
            this, "Выберите файл NNUE", QString(), "NNUE (*.nnue);;Все файлы (*)");
        if (!path.isEmpty()) {
            fsf_nnue_edit_->setText(path);
            fsf_nnue_path_ = path;
            save_settings();
            apply_fsf_settings(true);
        }
    });
    connect(btn_fsf_nnue_clear, &QPushButton::clicked, this, [this] {
        fsf_nnue_edit_->clear();
        fsf_nnue_path_.clear();
        save_settings();
        apply_fsf_settings(true);
    });
    connect(btn_dl_fsf_nnue_, &QPushButton::clicked, this, [this] { sync_->fetch_fsf_nnue(); });
    connect(btn_cancel_fsf_dl_, &QPushButton::clicked, this, [this] { sync_->cancel_fsf_download(); });
    auto sync_fsf_knobs = [this] {
        fsf_threads_ = spin_fsf_threads_->value();
        fsf_hash_mb_ = spin_fsf_hash_->value();
        fsf_multipv_ = spin_fsf_multipv_->value();
        fsf_movetime_ms_ = spin_fsf_movetime_->value();
        fsf_skill_ = spin_fsf_skill_->value();
        fsf_limit_elo_ = chk_fsf_limit_elo_->isChecked();
        fsf_elo_ = spin_fsf_elo_->value();
        spin_fsf_elo_->setEnabled(fsf_limit_elo_);
        spin_fsf_skill_->setEnabled(!fsf_limit_elo_);
        save_settings();
        apply_fsf_settings(false);
    };
    connect(spin_fsf_threads_, &QSpinBox::valueChanged, this, [sync_fsf_knobs](int) { sync_fsf_knobs(); });
    connect(spin_fsf_hash_, &QSpinBox::valueChanged, this, [sync_fsf_knobs](int) { sync_fsf_knobs(); });
    connect(spin_fsf_multipv_, &QSpinBox::valueChanged, this, [sync_fsf_knobs](int) { sync_fsf_knobs(); });
    connect(spin_fsf_movetime_, &QSpinBox::valueChanged, this, [sync_fsf_knobs](int) { sync_fsf_knobs(); });
    connect(spin_fsf_skill_, &QSpinBox::valueChanged, this, [sync_fsf_knobs](int) { sync_fsf_knobs(); });
    connect(chk_fsf_limit_elo_, &QCheckBox::toggled, this, [sync_fsf_knobs](bool) { sync_fsf_knobs(); });
    connect(spin_fsf_elo_, &QSpinBox::valueChanged, this, [sync_fsf_knobs](int) { sync_fsf_knobs(); });
    connect(piece_style_combo_, &QComboBox::currentIndexChanged, this, [this](int idx) {
        piece_style_index_ = idx;
        if (board_) {
            board_->set_piece_style(idx == 1 ? BoardWidget::PieceStyle::Unicode
                                             : BoardWidget::PieceStyle::Merida);
        }
        save_settings();
    });

    outer->setWidget(page);
    return outer;
}

void MainWindow::build_shortcuts() {
    auto add = [&](const QKeySequence& seq, auto fn) {
        auto* sc = new QShortcut(seq, this);
        connect(sc, &QShortcut::activated, this, fn);
    };
    add(QKeySequence(Qt::Key_Left), [this] { seek_ply(cursor_ - 1); });
    add(QKeySequence(Qt::Key_Right), [this] { seek_ply(cursor_ + 1); });
    add(QKeySequence(Qt::Key_Up), [this] { seek_ply(cursor_ - 2); });
    add(QKeySequence(Qt::Key_Down), [this] { seek_ply(cursor_ + 2); });
    add(QKeySequence(Qt::Key_Home), [this] { seek_ply(0); });
    add(QKeySequence(Qt::Key_End), [this] { seek_ply(static_cast<int>(history_.size())); });
    add(QKeySequence(Qt::Key_F), [this] { flip_board(); });
    add(QKeySequence(Qt::Key_Space), [this] {
        if (!in_game()) {
            analyze_btn_->setChecked(!analyze_btn_->isChecked());
            on_analysis_toggled(analyze_btn_->isChecked());
        }
    });
    add(QKeySequence(Qt::Key_Escape), [this] { on_escape(); });
    add(QKeySequence("Ctrl+N"), [this] { new_game(); });
    add(QKeySequence("Ctrl+O"), [this] { open_pgn(); });
    add(QKeySequence("Ctrl+L"), [this] { choose_net_file(); });
    add(QKeySequence("Ctrl+B"), [this] { open_archive_dialog(); });
}

void MainWindow::on_escape() {
    if (board_->cancel_promotion()) return;
    board_->clear_selection();
}

void MainWindow::flip_board() {
    flipped_ = !flipped_;
    board_->set_flipped(flipped_);
    eval_bar_->set_flipped(flipped_);
    update_clock_ui();
}

// ───────────────────────────── Position and search ────────────────────────

void MainWindow::new_game() {
    stop_search();
    join_retired();
    if (game_log_.active()) game_log_.reset();
    game_resigned_ = false;
    reset_clocks();
    has_hint_ = false;
    history_.clear();
    cursor_ = 0;
    evals_.clear();
    snapshots_.clear();
    tree_.clear();
    title_label_->clear();
    board_->clear_selection();
    board_->set_arrows({});
    hint_label_->clear();
    refresh_position();
}

void MainWindow::seek_ply(int ply) {
    const int clamped = std::clamp(ply, 0, static_cast<int>(history_.size()));
    if (clamped == cursor_) return;
    cursor_ = clamped;
    refresh_position();
}

void MainWindow::rebuild_position() {
    std::vector<uint32_t> view(history_.begin(), history_.begin() + cursor_);
    eng_ = Engine::from_moves(view, start_fen_);
    update_board();
}

void MainWindow::update_board() {
    board_->set_pieces(eng_.pieces());
    board_->set_legal(eng_.legal_moves());
    board_->set_side(eng_.side());
    if (cursor_ > 0 && cursor_ <= static_cast<int>(history_.size())) {
        board_->set_last_move(history_[static_cast<size_t>(cursor_ - 1)], true);
    } else {
        board_->set_last_move(0, false);
    }
    board_->set_flipped(flipped_);
    eval_bar_->set_flipped(flipped_);
    update_book();
    if (theory_) {
        QStringList played;
        played.reserve(cursor_);
        for (int i = 0; i < cursor_ && i < static_cast<int>(history_.size()); ++i) {
            played.push_back(QString::fromStdString(move_uci(history_[static_cast<size_t>(i)])));
        }
        theory_->set_played_moves(played);
    }
}

bool MainWindow::engine_to_move() const {
    const int stm = eng_.side();
    if (mode_index_ == 3) return true;
    if (mode_index_ == 1) return stm == 1;
    if (mode_index_ == 2) return stm == 0;
    return false;
}

bool MainWindow::hints_hidden() const {
    return chk_hints_ && !chk_hints_->isChecked() &&
           (mode_index_ == 1 || mode_index_ == 2) &&
           cursor_ == static_cast<int>(history_.size()) &&
           !engine_to_move();
}

void MainWindow::on_human_move(uint32_t move) {
    if (mode_index_ == 3) {
        status_->setText("В режиме самоигры ходит сеть. Смените режим, чтобы ходить самому.");
        return;
    }
    if (eng_.is_over() || game_resigned_ || flag_loser_ >= 0) return;
    if (in_game() && cursor_ == static_cast<int>(history_.size()) && engine_to_move()) {
        status_->setText("Сейчас ход сети.");
        return;
    }
    Engine probe = eng_;
    if (!probe.move(move)) return;

    if (cursor_ < static_cast<int>(history_.size()) &&
        history_[static_cast<size_t>(cursor_)] == move) {
        seek_ply(cursor_ + 1);
        return;
    }
    apply_move(move, false);
}

void MainWindow::apply_move(uint32_t move, bool by_engine) {
    (void)by_engine;
    if (in_game() && is_timed() && cursor_ == static_cast<int>(history_.size())) {
        const int mover = eng_.side();
        if (clock_running_ && clock_active_side_ == mover) {
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - clock_turn_start_)
                    .count();
            int64_t& rem = (mover == 0) ? white_ms_ : black_ms_;
            rem -= std::max<int64_t>(0, elapsed_ms);
            if (rem <= 0) {
                trigger_flag_timeout(mover);
                return;
            }
            rem += tc_inc_ms();
        } else if (!history_.empty()) {
            int64_t& rem = (mover == 0) ? white_ms_ : black_ms_;
            rem += tc_inc_ms();
        }
        clock_running_ = false;
        clock_timer_->stop();
    }

    if (in_game() && !game_log_.active() && !game_resigned_ && flag_loser_ < 0) {
        game_log_.start(mode_index_ == 1 ? "play_white"
                                         : mode_index_ == 2 ? "play_black" : "selfplay",
                        QFileInfo(net_path_value_).fileName());
    }
    history_.resize(static_cast<size_t>(cursor_));
    history_.push_back(move);
    cursor_ = static_cast<int>(history_.size());
    for (int k : evals_.keys())
        if (k >= cursor_) evals_.remove(k);
    for (int k : snapshots_.keys())
        if (k >= cursor_) snapshots_.remove(k);

    if (game_log_.active()) {
        const double ev = evals_.value(cursor_ - 1, 0.5);
        game_log_.set_move(cursor_ - 1, move, ev);
    }
    board_->clear_selection();
    refresh_position();
}

void MainWindow::refresh_position() {
    stop_search();
    rebuild_position();
    board_->set_arrows({});

    const bool at_end = (cursor_ == static_cast<int>(history_.size()));
    const bool over = eng_.is_over() || (at_end && (game_resigned_ || flag_loser_ >= 0));

    btn_resign_->setEnabled(in_game() && !over && mode_index_ != 3);
    btn_resign_->setVisible(in_game() && mode_index_ != 3);
    analyze_btn_->setVisible(!in_game());
    hint_label_->setVisible(in_game());
    spin_play_->setEnabled(!(in_game() && is_timed()));

    if (over) {
        stop_clock();
        if (game_log_.active() && at_end) {
            const float r = game_resigned_
                                ? (mode_index_ == 1 ? -1.0f : 1.0f)
                                : (flag_loser_ >= 0 ? (flag_loser_ == 0 ? -1.0f : 1.0f)
                                                    : eng_.result());
            game_log_.finish(r);
        }
        board_->set_interactive(false);
        if (game_resigned_ && at_end) {
            panel_->set_message("Сдача", "партия признана проигранной");
            eval_bar_->set_eval(0.5, 0, false);
        } else if (flag_loser_ >= 0 && at_end) {
            const QString msg = (flag_loser_ == 0) ? "Белые просрочили время · 0-1"
                                                   : "Чёрные просрочили время · 1-0";
            panel_->set_message("Время вышло", msg);
            const double wr = (flag_loser_ == 0) ? 0.0 : 1.0;
            eval_bar_->set_eval(wr, 0, true);
            evals_[cursor_] = wr;
            status_->setText("Партия окончена — " + msg.toLower());
        } else {
            const float r = eng_.result();
            const QString msg = std::abs(r) < 1e-6f ? "Ничья"
                                                    : (r > 0.0f ? "Белые выиграли" : "Чёрные выиграли");
            panel_->set_message(std::abs(r) > 0.5f ? "Мат" : "Ничья", msg);
            const double wr = std::abs(r) < 1e-6f ? 0.5 : (r > 0.0f ? 1.0 : 0.0);
            eval_bar_->set_eval(wr, 0, true);
            evals_[cursor_] = wr;
            status_->setText("Партия окончена — " + msg.toLower());
        }
        update_clock_ui();
        update_eval_graph();
        update_moves_table();
        return;
    }

    if (in_game() && is_timed()) {
        if (at_end && (!history_.empty() || engine_to_move())) {
            const int active = eng_.side();
            const int cur_ply = static_cast<int>(history_.size());
            if (!clock_running_ || clock_active_side_ != active || clock_ply_ != cur_ply) {
                start_clock_for(active);
            }
        } else if (!at_end) {
            // Keep running if already started; UI remains visible.
        } else {
            update_clock_ui();
        }
    } else {
        stop_clock();
        update_clock_ui();
    }

    // Show saved snapshot or ttable cache immediately if available.
    const bool eng_ready = active_engine_ready();
    if (snapshots_.contains(cursor_)) {
        apply_payload(snapshots_[cursor_], false);
    } else if (!use_fsf() && net_.loaded()) {
        const Node* cached = tree_.find(eng_.hash());
        if (cached && cached->visits > 0 && cached->expanded) {
            apply_payload(Search::collect(cached, eng_, eng_.side(), cached->visits, 0, 0, true),
                          false);
        } else {
            panel_->clear();
            if (evals_.contains(cursor_)) {
                eval_bar_->set_eval(evals_[cursor_], 0, true);
            } else {
                eval_bar_->set_eval(0.5, 0, false);
            }
        }
    } else if (eng_ready) {
        panel_->clear();
        if (evals_.contains(cursor_)) {
            eval_bar_->set_eval(evals_[cursor_], 0, true);
        } else {
            eval_bar_->set_eval(0.5, 0, false);
        }
    } else {
        if (use_fsf()) {
            panel_->set_message("Fairy-Stockfish не настроен",
                                "Откройте «Настройки» → «Скачать FSF 14 LB»");
        } else {
            panel_->set_message("Сеть не загружена", "кнопка «Сеть…» или Ctrl+L");
        }
        eval_bar_->set_eval(0.5, 0, false);
    }

    if (!in_game()) {
        board_->set_interactive(true);
        if (analyze_btn_->isChecked() && eng_ready) {
            start_search(Purpose::Analysis, spin_analysis_->value());
        } else if (eng_ready && !snapshots_.contains(cursor_)) {
            status_->setText(
                QString("Полуход %1 · анализ остановлен — Пробел, чтобы запустить").arg(cursor_));
        }
    } else if (!at_end) {
        // Reviewing an earlier position while in a game mode.
        board_->set_interactive(true);
        status_->setText(QString("Просмотр полухода %1 из %2").arg(cursor_).arg(history_.size()));
    } else if (engine_to_move()) {
        board_->set_interactive(false);
        panel_->set_thinking(true);
        hint_label_->clear();
        if (is_timed() && eng_ready) {
            const int64_t rem = (eng_.side() == 0) ? white_ms_ : black_ms_;
            const int budget = engine_time_budget_ms(rem, tc_inc_ms(), static_cast<int>(history_.size()));
            start_search(Purpose::Engine, 0, budget);
        } else if (has_hint_ && eng_ready) {
            start_search(Purpose::Compare, spin_shallow_->value());
        } else if (eng_ready) {
            start_search(Purpose::Engine, spin_play_->value());
        }
    } else {
        board_->set_interactive(true);
        if (hints_hidden()) {
            panel_->set_message("Твой ход", "подсказки скрыты");
            board_->set_arrows({});
            eval_bar_->set_eval(0.5, 0, false);
            if (eng_ready && !is_timed()) start_search(Purpose::Hint, spin_shallow_->value());
        } else if (eng_ready) {
            const int budget =
                spin_analysis_->value() > 0 ? spin_analysis_->value() : spin_play_->value();
            start_search(Purpose::Hint, budget);
        }
    }

    update_eval_graph();
    update_moves_table();
}

void MainWindow::start_search(Purpose purpose, int max_sims, int max_time_ms) {
    if (eng_.is_over()) return;

    if (use_fsf()) {
        if (!ensure_fsf_started(false)) return;
        stop_search();

        std::vector<uint32_t> view(history_.begin(), history_.begin() + cursor_);
        purpose_ = purpose;
        ++token_;
        search_started_ = std::chrono::steady_clock::now();

        FsfSearchRequest req;
        req.history = std::move(view);
        req.start_fen = start_fen_;
        req.is_gothic = !start_fen_.empty();
        req.token = token_;
        switch (purpose) {
            case Purpose::Analysis:
                req.multipv = fsf_multipv_;
                req.max_nodes = (max_sims > 0) ? static_cast<int64_t>(max_sims) : 0;
                req.apply_strength_limit = false;
                break;
            case Purpose::Hint:
                req.multipv = hints_hidden() ? 1 : fsf_multipv_;
                if (hints_hidden()) {
                    req.max_time_ms = 220;
                } else {
                    req.max_nodes = (spin_analysis_->value() > 0)
                                        ? static_cast<int64_t>(spin_analysis_->value())
                                        : 0;
                }
                req.apply_strength_limit = false;
                break;
            case Purpose::Compare:
                req.multipv = 1;
                req.max_time_ms = 220;
                req.apply_strength_limit = false;
                break;
            case Purpose::Engine:
                req.multipv = 1;
                req.max_time_ms = (max_time_ms > 0) ? max_time_ms : fsf_movetime_ms_;
                req.apply_strength_limit = true;
                break;
        }
        fsf_->start_search(req);
        return;
    }

    if (!net_.loaded()) return;
    stop_search();

    std::vector<uint32_t> view(history_.begin(), history_.begin() + cursor_);
    QThread* prev = retired_.empty() ? nullptr : retired_.back();
    if (!prev && tree_.size() > TT_MAX_NODES) tree_.prune(eng_.hash());

    purpose_ = purpose;
    ++token_;
    search_started_ = std::chrono::steady_clock::now();
    search_ = new Search(&tree_, &net_, std::move(view), start_fen_, max_sims,
                         spin_cpuct_->value() / 1000.0, spin_contempt_->value() / 100.0,
                         token_, prev, this, max_time_ms);
    connect(search_, &Search::snapshot, this, &MainWindow::on_snapshot);
    search_->start();
}

void MainWindow::stop_search() {
    if (fsf_) fsf_->stop_search();
    // Prune finished background threads.
    for (auto it = retired_.begin(); it != retired_.end();) {
        if (!(*it)->isRunning()) {
            delete *it;
            it = retired_.erase(it);
        } else {
            ++it;
        }
    }
    if (!search_) return;
    Search* s = search_;
    search_ = nullptr;
    s->disconnect(this);
    s->stop();
    if (s->isRunning()) {
        retired_.push_back(s);
    } else {
        delete s;
    }
}

void MainWindow::join_retired() {
    for (Search* s : retired_) {
        s->stop();
        s->wait();
        delete s;
    }
    retired_.clear();
}

void MainWindow::on_variant_changed(int index) {
    start_fen_ = (index == 1) ? kGothicFen : "";
    if (theory_) theory_->set_variant(index == 1);
    new_game();

    QString dir = archive_dir_;
    if (!dir.isEmpty()) {
        const QString want = (index == 1) ? "archive_gothic" : "archive";
        QDir d(dir);
        d.cdUp();
        const QString candidate = d.filePath(want);
        if (QFileInfo(candidate).isDir()) dir = candidate;
    }
    if (!dir.isEmpty() && QFileInfo(dir).isDir()) start_archive_load(dir);
}

void MainWindow::on_analysis_toggled(bool on) {
    if (on && !active_engine_ready()) {
        if (use_fsf() && ensure_fsf_started(true)) {
            // Started successfully; continue below.
        } else {
            analyze_btn_->setChecked(false);
            analyze_btn_->setText("▶ Анализ");
            status_->setText(
                use_fsf()
                    ? "Сначала настройте Fairy-Stockfish во вкладке «Настройки»"
                    : "Сначала загрузите сеть: кнопка «Сеть…» (Ctrl+L)");
            return;
        }
    }
    analyze_btn_->setText(on ? "⏸ Стоп" : "▶ Анализ");
    if (on) {
        refresh_position();
    } else {
        stop_search();
        panel_->show_idle();
        board_->set_arrows({});
        status_->setText("Анализ остановлен");
    }
}

QMap<int, double> MainWindow::graph_evals() const {
    if (hints_hidden()) {
        QMap<int, double> out = evals_;
        out.remove(cursor_);
        return out;
    }
    return evals_;
}

void MainWindow::update_eval_graph() {
    graph_->set_data(graph_evals(), cursor_, static_cast<int>(history_.size()));
}

void MainWindow::update_moves_table() {
    const int n = static_cast<int>(history_.size());
    const QMap<int, double> evs = graph_evals();
    const bool hide_best = hints_hidden();
    const QLocale loc = QLocale::c();
    const QFont mono = QFontDatabase::systemFont(QFontDatabase::FixedFont);

    moves_table_->blockSignals(true);
    moves_table_->setRowCount(n);
    for (int i = 0; i < n; ++i) {
        const uint32_t played = history_[static_cast<size_t>(i)];
        const QString num_str =
            (i % 2 == 0) ? QString("%1.").arg(i / 2 + 1) : QString("%1…").arg(i / 2 + 1);
        auto* num = new QTableWidgetItem(num_str);
        num->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
        num->setForeground(QColor("#808080"));

        auto* mv = new QTableWidgetItem(QString::fromStdString(move_uci(played)));
        mv->setFont(mono);

        QString wr_str;
        if (evs.contains(i + 1))
            wr_str = QString("%1%").arg(evs.value(i + 1) * 100.0, 0, 'f', 0);
        auto* ev = new QTableWidgetItem(wr_str);
        ev->setTextAlignment(Qt::AlignCenter);

        uint32_t best_mv = 0;
        bool has_best = false;
        QString nodes_str;
        if (snapshots_.contains(i)) {
            const SearchResult& sn = snapshots_[i];
            if (!sn.moves.isEmpty() && !(hide_best && i == cursor_)) {
                best_mv = sn.moves.front().move;
                has_best = true;
            }
            nodes_str = loc.toString(sn.sims);
        }
        auto* best_item =
            new QTableWidgetItem(has_best ? QString::fromStdString(move_uci(best_mv)) : QString());
        best_item->setFont(mono);
        best_item->setForeground(QColor("#8a8a8a"));
        best_item->setTextAlignment(Qt::AlignLeft | Qt::AlignVCenter);

        auto* nodes_item = new QTableWidgetItem(nodes_str);
        nodes_item->setForeground(QColor("#8a8a8a"));
        nodes_item->setTextAlignment(Qt::AlignCenter);

        if (has_best && best_mv != played) mv->setForeground(QColor("#e0932b"));

        moves_table_->setItem(i, 0, num);
        moves_table_->setItem(i, 1, mv);
        moves_table_->setItem(i, 2, ev);
        moves_table_->setItem(i, 3, best_item);
        moves_table_->setItem(i, 4, nodes_item);
    }

    const int row = cursor_ - 1;
    if (row >= 0 && row < moves_table_->rowCount()) {
        moves_table_->selectRow(row);
        moves_table_->scrollToItem(moves_table_->item(row, 0), QAbstractItemView::PositionAtCenter);
    } else {
        moves_table_->clearSelection();
        if (cursor_ == 0) moves_table_->scrollToTop();
    }
    moves_table_->blockSignals(false);
}

void MainWindow::show_hint_text(const QString& text, bool strong) {
    hint_label_->setText(text);
    hint_label_->setStyleSheet(
        QString("color: %1; padding: 2px 4px;").arg(strong ? theme::FG : theme::FG_DIM));
}

void MainWindow::apply_payload(const SearchResult& r, bool live) {
    const bool hide = hints_hidden();
    if (hide) {
        panel_->set_message("Твой ход", "подсказки скрыты");
        board_->set_arrows({});
        eval_bar_->set_eval(0.5, 0, false);
    } else {
        panel_->show_result(r);
        board_->set_arrows(r.moves.mid(0, 5));
    }

    double wr_stm = (r.root_q + 1.0) / 2.0;
    int mate_in = 0;
    if (r.is_uci) {
        mate_in = r.root_mate_in;
    } else if (!r.moves.isEmpty() && r.moves.front().mate) {
        wr_stm = 1.0;
        mate_in = (r.stm == 0) ? 1 : -1;
    }
    const double wr_white = (r.stm == 0) ? wr_stm : (1.0 - wr_stm);
    if (!hide) eval_bar_->set_eval(wr_white, mate_in, true, r.is_uci && r.has_cp, r.root_cp);
    evals_[cursor_] = wr_white;

    const QLocale loc = QLocale::c();
    const QString side = (r.stm == 0) ? "белые" : "чёрные";
    if (r.is_uci) {
        QString ev;
        if (!hide) {
            if (mate_in != 0) {
                ev = QString("  ·  #%1 (%2)")
                         .arg(std::abs(mate_in))
                         .arg(mate_in > 0 ? "белые" : "чёрные");
            } else if (r.has_cp) {
                const double p = r.root_cp / 100.0;
                ev = QString("  ·  %1%2 (белые %3%)")
                         .arg(p >= 0.0 ? "+" : "")
                         .arg(p, 0, 'f', 2)
                         .arg(wr_white * 100.0, 0, 'f', 1);
            } else {
                ev = QString("  ·  белые %1%").arg(wr_white * 100.0, 0, 'f', 1);
            }
        }
        const QString nnue_tag = (fsf_ && fsf_->nnue_active()) ? "NNUE" : "HCE";
        if (live) {
            const QString nps_s =
                r.nps >= 1'000'000 ? QString("%1M").arg(r.nps / 1'000'000.0, 0, 'f', 2)
                                   : (r.nps >= 1000 ? QString("%1k").arg(r.nps / 1000)
                                                    : QString::number(r.nps));
            const QString state = r.finished ? QStringLiteral("готово") : (nps_s + " узл/с");
            status_->setText(QString("Stockfish (%1)  ·  ходят %2  ·  D %3/%4  ·  узлов %5  ·  %6%7")
                                 .arg(nnue_tag, side)
                                 .arg(r.depth)
                                 .arg(r.seldepth)
                                 .arg(loc.toString(static_cast<qlonglong>(r.nodes)))
                                 .arg(state, ev));
        } else {
            status_->setText(QString("Полуход %1  ·  Stockfish D %2, %3 узлов%4")
                                 .arg(cursor_)
                                 .arg(r.depth)
                                 .arg(loc.toString(static_cast<qlonglong>(r.nodes)))
                                 .arg(ev));
        }
        return;
    }

    const QString ev = hide ? QString() : QString("  ·  белые %1%").arg(wr_white * 100.0, 0, 'f', 1);
    if (live) {
        const double elapsed =
            std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                         search_started_)
                               .count());
        const int fresh = std::max(0, r.sims - r.reused);
        const QString state =
            r.finished ? QStringLiteral("готово")
                       : QString("%1 узл/с").arg(loc.toString(static_cast<int>(fresh / elapsed)));
        const QString reused_txt =
            r.reused > 0 ? QString(" (из прошлого поиска %1)").arg(loc.toString(r.reused)) : QString();
        status_->setText(QString("Ходят %1  ·  узлов %2%3  ·  %4%5")
                             .arg(side, loc.toString(r.sims), reused_txt, state, ev));
    } else {
        status_->setText(QString("Полуход %1  ·  сохранённый анализ, %2 узлов%3")
                             .arg(cursor_)
                             .arg(loc.toString(r.sims))
                             .arg(ev));
    }
}

void MainWindow::on_snapshot(const SearchResult& r) {
    if (r.token != token_) return;
    if (r.game_over) return;

    const double wr_stm = (r.root_q + 1.0) / 2.0;
    const double eval_white = (r.stm == 0) ? wr_stm : (1.0 - wr_stm);

    switch (purpose_) {
        case Purpose::Analysis:
            snapshots_[cursor_] = r;
            apply_payload(r, true);
            update_eval_graph();
            update_moves_table();
            break;

        case Purpose::Hint:
            snapshots_[cursor_] = r;
            apply_payload(r, true);
            update_eval_graph();
            update_moves_table();
            if (r.finished && !r.moves.isEmpty()) {
                has_hint_ = true;
                hint_move_ = r.moves.front().move;
                hint_eval_ = eval_white;
            }
            break;

        case Purpose::Compare:
            if (!r.finished) break;
            if (has_hint_ && cursor_ > 0) {
                const bool human_white = (mode_index_ == 1);
                const double delta_white = eval_white - hint_eval_;
                const double delta_human = human_white ? delta_white : -delta_white;
                const uint32_t played = history_[static_cast<size_t>(cursor_ - 1)];
                const QString played_s = QString::fromStdString(move_uci(played));
                const QString best_s = QString::fromStdString(move_uci(hint_move_));
                if (played == hint_move_) {
                    show_hint_text(QString("Твой ход %1 — лучший по мнению движка (%2)")
                                       .arg(played_s, eval_text(eval_white)),
                                   true);
                } else {
                    show_hint_text(
                        QString("Твой ход %1: %2%3 от лучшего. Движок предлагал %4 и оценивал "
                                "позицию в %5")
                            .arg(played_s)
                            .arg(delta_human >= 0 ? "+" : "")
                            .arg(delta_human * 100.0, 0, 'f', 0)
                            .arg(best_s, eval_text(hint_eval_)),
                        true);
                }
                evals_[cursor_] = eval_white;
                if (game_log_.active()) game_log_.set_move(cursor_ - 1, played, eval_white);
                update_eval_graph();
                update_moves_table();
                has_hint_ = false;
            }
            if (in_game() && cursor_ == static_cast<int>(history_.size()) && engine_to_move()) {
                panel_->set_thinking(true);
                start_search(Purpose::Engine, spin_play_->value());
            } else {
                panel_->set_thinking(false);
            }
            break;

        case Purpose::Engine: {
            snapshots_[cursor_] = r;
            const QLocale loc = QLocale::c();
            const double elapsed = std::max(
                1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                    search_started_)
                          .count());
            const int fresh = std::max(0, r.sims - r.reused);
            const int nps = static_cast<int>(fresh / elapsed);
            if (!r.finished) {
                if (r.is_uci) {
                    const QString nps_s =
                        r.nps >= 1'000'000 ? QString("%1M").arg(r.nps / 1'000'000.0, 0, 'f', 2)
                                           : (r.nps >= 1000 ? QString("%1k").arg(r.nps / 1000)
                                                            : QString::number(r.nps));
                    status_->setText(QString("Stockfish думает: D %1/%2 · %3 узл. · %4 узл/с")
                                         .arg(r.depth)
                                         .arg(r.seldepth)
                                         .arg(loc.toString(static_cast<qlonglong>(r.nodes)))
                                         .arg(nps_s));
                } else if (is_timed()) {
                    status_->setText(QString("Сеть думает: %1 узл. · %2 узл/с")
                                         .arg(loc.toString(r.sims), loc.toString(nps)));
                } else if (spin_play_->value() > 1) {
                    status_->setText(QString("Сеть думает: %1 / %2 узл. · %3 узл/с")
                                         .arg(loc.toString(r.sims),
                                              loc.toString(spin_play_->value()),
                                              loc.toString(nps)));
                }
            }
            if (r.finished && !r.moves.isEmpty() && in_game() &&
                cursor_ == static_cast<int>(history_.size()) && engine_to_move() &&
                flag_loser_ < 0) {
                const uint32_t best = r.moves.front().move;
                evals_[cursor_] = eval_white;
                const quint64 tok = token_;
                QTimer::singleShot(20, this, [this, best, tok] {
                    if (tok == token_ && in_game() &&
                        cursor_ == static_cast<int>(history_.size()) && engine_to_move() &&
                        flag_loser_ < 0) {
                        apply_move(best, true);
                    }
                });
            }
            break;
        }
    }
}

void MainWindow::update_book() {
    if (archive_thread_ && archive_thread_->index()->book_ready()) {
        const ArchiveIndex* idx = archive_thread_->index();
        book_->set_book_data(idx->book_entry(eng_.hash()), true, eng_.side(), cursor_,
                             idx->max_book_ply());
    }
}

void MainWindow::start_archive_load(const QString& dir) {
    if (dir.isEmpty() || !QFileInfo(dir).isDir()) return;
    if (archive_thread_) {
        archive_thread_->disconnect();
        delete archive_thread_;
        archive_thread_ = nullptr;
    }
    archive_dir_ = dir;
    archive_path_->setText(dir);
    save_settings();

    auto* thread = new ArchiveLoadThread(dir, 32, start_fen_, this);
    archive_thread_ = thread;
    book_->set_loading("читаю архив…");
    archive_->set_status("читаю архив…");
    if (archive_dialog_ && archive_dialog_->isVisible())
        archive_dialog_->update_archive_view(nullptr, "Архив загружается…");

    connect(thread, &ArchiveLoadThread::progress, this, [this](const QString& t) {
        status_->setText(t);
        book_->set_loading(t);
    });
    connect(thread, &ArchiveLoadThread::meta_ready, this, [this] {
        const ArchiveIndex* idx = archive_thread_->index();
        archive_->set_index(idx);
        archive_->refresh();
        if (archive_dialog_ && archive_dialog_->isVisible())
            archive_dialog_->update_archive_view(idx);
        book_->set_loading("строю книгу дебютов…");
        status_->setText(
            QString("Архив: %1 партий, строю книгу…").arg(idx->real_game_count()));
    });
    connect(thread, &ArchiveLoadThread::book_ready, this, [this] {
        update_book();
        const ArchiveIndex* idx = archive_thread_->index();
        status_->setText(QString("Архив: %1 партий, книга %2 позиций · %3 с")
                             .arg(idx->real_game_count())
                             .arg(idx->book_positions())
                             .arg(idx->load_seconds(), 0, 'f', 0));
    });
    connect(thread, &ArchiveLoadThread::failed, this, [this](const QString& t) {
        status_->setText(t);
        book_->set_status("архив не загружен:\n" + t);
        archive_->set_status(t);
        if (archive_dialog_ && archive_dialog_->isVisible())
            archive_dialog_->update_archive_view(nullptr, t);
    });
    thread->start();
}

void MainWindow::open_archive_dialog() {
    if (!archive_dialog_) {
        archive_dialog_ = new ArchiveDialog(this);
        connect(archive_dialog_, &ArchiveDialog::directory_chosen, this,
                &MainWindow::start_archive_load);
        connect(archive_dialog_, &ArchiveDialog::load_game, this, &MainWindow::open_archive_game);
    }
    const ArchiveIndex* idx = (archive_thread_ && archive_thread_->index()->game_count() > 0)
                                  ? archive_thread_->index()
                                  : nullptr;
    const QString st =
        (archive_thread_ && archive_thread_->isRunning()) ? QStringLiteral("Архив загружается…")
                                                          : QString();
    archive_dialog_->update_archive_view(idx, st);
    archive_dialog_->show();
    archive_dialog_->raise();
    archive_dialog_->activateWindow();
}

void MainWindow::open_archive_game(int gid) {
    if (!archive_thread_) return;
    const ArchiveIndex* idx = archive_thread_->index();
    const std::vector<uint32_t> raw_moves = idx->game_moves(gid);
    if (raw_moves.empty()) {
        QMessageBox::information(this, "Пустая партия",
                                 "У этой записи нет ходов, которые можно проиграть.");
        return;
    }
    Engine probe = start_fen_.empty() ? Engine() : Engine::from_fen(start_fen_);
    std::vector<uint32_t> moves;
    moves.reserve(raw_moves.size());
    for (uint32_t m : raw_moves) {
        if (probe.is_over() || !probe.move(m)) break;
        moves.push_back(m);
    }
    if (moves.empty()) return;

    stop_search();
    game_log_.reset();
    game_resigned_ = false;
    reset_clocks();
    has_hint_ = false;
    history_ = std::move(moves);
    cursor_ = 0;  // start at ply 0 like gui.py so user can step through with arrows
    evals_.clear();
    snapshots_.clear();
    tree_.clear();

    const GameMeta& gm = idx->game(gid);
    const QString r_str = gm.result > 0 ? "1-0" : (gm.result < 0 ? "0-1" : "½-½");
    const QString term = format_term(gm.term);
    title_label_->setText(QString("Архив #%1 · %2 · %3").arg(gid).arg(r_str, term));
    board_->clear_selection();
    refresh_position();
    status_->setText(QString("Партия #%1 из архива: %2, %3, %4 полуходов. ← → или колесо мыши — листать.")
                         .arg(gid)
                         .arg(r_str, term)
                         .arg(history_.size()));
}

void MainWindow::open_theory_line(const QStringList& moves_uci, int seek_target, const QString& title) {
    if (moves_uci.isEmpty()) return;
    Engine probe = start_fen_.empty() ? Engine() : Engine::from_fen(start_fen_);
    std::vector<uint32_t> moves;
    moves.reserve(static_cast<size_t>(moves_uci.size()));
    for (const QString& token_raw : moves_uci) {
        const QString token = token_raw.trimmed().toLower();
        const std::vector<uint32_t> legal = probe.legal_moves();
        uint32_t found = 0xFFFFFFFFu;
        for (uint32_t m : legal) {
            if (QString::fromStdString(move_uci(m)) == token) {
                found = m;
                break;
            }
        }
        if (found == 0xFFFFFFFFu) break;
        probe.move(found);
        moves.push_back(found);
        if (probe.is_over()) break;
    }
    if (moves.empty()) return;

    stop_search();
    if (mode_index_ != 0 && mode_) {
        QSignalBlocker b(mode_);
        mode_->setCurrentIndex(0);
        mode_index_ = 0;
        hint_label_->setVisible(false);
    }
    game_log_.reset();
    game_resigned_ = false;
    reset_clocks();
    has_hint_ = false;
    history_ = std::move(moves);
    cursor_ = std::clamp(seek_target, 0, static_cast<int>(history_.size()));
    evals_.clear();
    snapshots_.clear();
    tree_.clear();

    title_label_->setText(title);
    board_->clear_selection();
    refresh_position();
    status_->setText(QString("Теория: %1 (полуход %2 из %3). ← → или колесо мыши — листать.")
                         .arg(title)
                         .arg(cursor_)
                         .arg(history_.size()));
}

void MainWindow::open_pgn(const QString& file) {
    const QString path = file.isEmpty()
                             ? QFileDialog::getOpenFileName(this, "Открыть партию", QString(),
                                                            "Партии (*.pgn *.txt *.uci);;Все файлы (*)")
                             : file;
    if (path.isEmpty()) return;
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, "Партия", "Не удалось открыть " + path);
        return;
    }
    QString text = QString::fromUtf8(f.readAll());
    text.remove(QRegularExpression("\\[[^\\]]*\\]"));
    text.remove(QRegularExpression("\\{[^}]*\\}"));
    text.remove(QRegularExpression(";[^\\n]*"));
    static const QRegularExpression move_re("\\b([a-j][1-8][a-j][1-8][qrbnacQRBNAC]?)\\b");

    std::vector<uint32_t> moves;
    Engine probe = start_fen_.empty() ? Engine() : Engine::from_fen(start_fen_);
    auto it = move_re.globalMatch(text);
    while (it.hasNext()) {
        const QString token = it.next().captured(1).toLower();
        const std::vector<uint32_t> legal = probe.legal_moves();
        uint32_t found = 0xFFFFFFFFu;
        for (uint32_t m : legal) {
            if (QString::fromStdString(move_uci(m)) == token) {
                found = m;
                break;
            }
        }
        if (found == 0xFFFFFFFFu) {
            QMessageBox::warning(
                this, "Ход не по правилам",
                QString("Полуход %1 (%2) не находится среди возможных.\nЗагружено %3 полуходов до него.")
                    .arg(moves.size() + 1)
                    .arg(token)
                    .arg(moves.size()));
            break;
        }
        probe.move(found);
        moves.push_back(found);
        if (probe.is_over()) break;
    }
    if (moves.empty()) {
        QMessageBox::warning(this, "Партия", "В файле не нашлось ходов вида e2e4.");
        return;
    }
    stop_search();
    game_log_.reset();
    game_resigned_ = false;
    reset_clocks();
    has_hint_ = false;
    history_ = std::move(moves);
    cursor_ = 0;  // start at ply 0 like gui.py
    evals_.clear();
    snapshots_.clear();
    tree_.clear();
    title_label_->setText(QFileInfo(path).fileName());
    board_->clear_selection();
    refresh_position();
    status_->setText(
        QString("Загружена партия: %1 полуходов. ← → или колесо мыши — листать.")
            .arg(history_.size()));
}

void MainWindow::resign_game() {
    if (!in_game() || mode_index_ == 3 || eng_.is_over() || game_resigned_ || flag_loser_ >= 0)
        return;
    stop_search();
    stop_clock();
    game_resigned_ = true;
    cursor_ = static_cast<int>(history_.size());
    refresh_position();
    status_->setText("Партия проиграна: сдача");
}

// ───────────────────────────────── Clocks ─────────────────────────────────

bool MainWindow::is_timed() const {
    return tc_index_ > 0 && tc_index_ < kTimeControlCount;
}

int64_t MainWindow::tc_base_ms() const {
    if (!is_timed()) return 0;
    return static_cast<int64_t>(kTimeControls[tc_index_].base_sec) * 1000LL;
}

int64_t MainWindow::tc_inc_ms() const {
    if (!is_timed()) return 0;
    return static_cast<int64_t>(kTimeControls[tc_index_].inc_sec) * 1000LL;
}

int64_t MainWindow::displayed_ms(int side) const {
    int64_t ms = (side == 0) ? white_ms_ : black_ms_;
    if (clock_running_ && clock_active_side_ == side) {
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - clock_turn_start_)
                                 .count();
        ms -= std::max<int64_t>(0, elapsed);
    }
    return std::max<int64_t>(0, ms);
}

void MainWindow::reset_clocks() {
    if (clock_timer_) clock_timer_->stop();
    clock_running_ = false;
    clock_active_side_ = 0;
    clock_ply_ = -1;
    flag_loser_ = -1;
    white_ms_ = tc_base_ms();
    black_ms_ = tc_base_ms();
    update_clock_ui();
}

void MainWindow::start_clock_for(int side) {
    if (!is_timed() || flag_loser_ >= 0) return;
    clock_active_side_ = side;
    clock_ply_ = static_cast<int>(history_.size());
    clock_turn_start_ = std::chrono::steady_clock::now();
    clock_running_ = true;
    if (clock_timer_ && !clock_timer_->isActive()) clock_timer_->start();
    update_clock_ui();
}

void MainWindow::stop_clock() {
    if (clock_running_) {
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - clock_turn_start_)
                                 .count();
        int64_t& rem = (clock_active_side_ == 0) ? white_ms_ : black_ms_;
        rem = std::max<int64_t>(0, rem - std::max<int64_t>(0, elapsed));
        clock_running_ = false;
    }
    if (clock_timer_) clock_timer_->stop();
}

void MainWindow::update_clock_ui() {
    if (!clock_top_frame_ || !clock_bot_frame_) return;
    const bool show = in_game() && is_timed();
    clock_top_frame_->setVisible(show);
    clock_bot_frame_->setVisible(show);
    if (!show) return;

    const int top_side = flipped_ ? 0 : 1;
    const int bot_side = flipped_ ? 1 : 0;

    auto fill = [&](QFrame* frame, QLabel* side_lbl, QLabel* time_lbl, int side) {
        const int64_t ms = displayed_ms(side);
        const bool active = clock_running_ && clock_active_side_ == side && flag_loser_ < 0;
        const bool low = ms < 20'000;
        side_lbl->setText(side == 0 ? "Белые" : "Чёрные");
        time_lbl->setText(format_clock_ms(ms));
        side_lbl->setStyleSheet(QString("color: %1; font-weight: %2;")
                                    .arg(active ? theme::FG : theme::FG_DIM)
                                    .arg(active ? "bold" : "normal"));
        const QString tcol = (ms == 0 || low) ? QStringLiteral("#cf4f3a")
                                              : (active ? QStringLiteral("#3fb35f") : theme::FG);
        time_lbl->setStyleSheet(QString("color: %1;").arg(tcol));
        frame->setStyleSheet(
            active ? QString("QFrame#toolbar { border: 1px solid %1; }").arg(theme::ACCENT)
                   : QString());
    };
    fill(clock_top_frame_, clock_top_side_, clock_top_time_, top_side);
    fill(clock_bot_frame_, clock_bot_side_, clock_bot_time_, bot_side);
}

void MainWindow::on_clock_tick() {
    if (!clock_running_ || !in_game() || !is_timed()) {
        if (clock_timer_) clock_timer_->stop();
        return;
    }
    const int64_t rem = displayed_ms(clock_active_side_);
    update_clock_ui();
    if (rem <= 0) {
        trigger_flag_timeout(clock_active_side_);
    }
}

void MainWindow::trigger_flag_timeout(int loser_side) {
    if (flag_loser_ >= 0) return;
    flag_loser_ = loser_side;
    if (loser_side == 0) white_ms_ = 0;
    else black_ms_ = 0;
    clock_running_ = false;
    if (clock_timer_) clock_timer_->stop();
    stop_search();
    cursor_ = static_cast<int>(history_.size());
    refresh_position();
}

int MainWindow::engine_time_budget_ms(int64_t rem_ms, int64_t inc_ms, int plies) {
    const double moves_to_go = (plies < 24) ? 38.0 : 28.0;
    const double target = rem_ms / moves_to_go + inc_ms * 0.75;
    const double reserve = std::min(rem_ms * 0.25, 1500.0);
    const double cap = std::max(40.0, std::min(rem_ms * 0.30, rem_ms - reserve));
    return std::clamp(static_cast<int>(target), 40, static_cast<int>(cap));
}

// ───────────────────────────────── Network ────────────────────────────────

void MainWindow::choose_net_file() {
    const QString path = QFileDialog::getOpenFileName(
        this, "Загрузить сеть", QString(),
        "Сеть (*.onnx *.pth);;ONNX-модель (*.onnx);;Чекпоинт PyTorch (*.pth)");
    if (!path.isEmpty()) set_net(path);
}

QString MainWindow::convert_pth_to_onnx(const QString& pth_path) {
    const QFileInfo pth_fi(pth_path);
    const QString dst = pth_fi.path() + "/" + pth_fi.completeBaseName() + ".onnx";
    if (QFileInfo::exists(dst) &&
        QFileInfo(dst).lastModified() >= pth_fi.lastModified()) {
        return dst;
    }
    const QString py = trainer_->python_path();
    const QString dir = trainer_->train_dir();
    if (py.isEmpty() || dir.isEmpty() || !QFileInfo::exists(dir + "/export_onnx.py")) {
        QMessageBox::warning(
            this, "Нужен PyTorch",
            "Чтобы открыть .pth напрямую, укажите Python с PyTorch и каталог python_src "
            "во вкладке «Тренировка».\nЛибо конвертируйте заранее:\n"
            "    python export_onnx.py чекпоинт.pth сеть.onnx");
        return {};
    }
    status_->setText(QString("Конвертация %1 в ONNX…").arg(pth_fi.fileName()));
    QApplication::setOverrideCursor(Qt::WaitCursor);
    QApplication::processEvents();
    QProcess proc;
    proc.setWorkingDirectory(dir);
    proc.setProcessChannelMode(QProcess::MergedChannels);
    proc.start(py, {"export_onnx.py", pth_path, dst});
    const bool finished = proc.waitForFinished(120'000);
    QApplication::restoreOverrideCursor();
    if (!finished || proc.exitCode() != 0 || !QFileInfo::exists(dst)) {
        const QString out = QString::fromLocal8Bit(proc.readAll());
        QMessageBox::critical(this, "Не удалось конвертировать",
                              out.isEmpty() ? proc.errorString() : out);
        return {};
    }
    return dst;
}

void MainWindow::set_net(const QString& raw_path) {
    QString path = raw_path;
    if (path.endsWith(".pth", Qt::CaseInsensitive)) {
        path = convert_pth_to_onnx(path);
        if (path.isEmpty()) return;
    }

    stop_search();
    join_retired();
    Net::set_cuda_search_dirs(collect_extra_cuda_dirs());
    status_->setText("Загружаю сеть…");
    QApplication::setOverrideCursor(Qt::WaitCursor);
    QApplication::processEvents();

    const QString dev = kDeviceIds.value(device_->currentIndex(), "auto");
    std::string err;
    const bool ok = net_.load(path.toStdString(), dev.toStdString(), &err);
    QApplication::restoreOverrideCursor();
    if (!ok) {
        status_->setText("Сеть не загружена");
        if (dev == "cuda" && !headless_) {
            QMessageBox box(this);
            box.setIcon(QMessageBox::Warning);
            box.setWindowTitle("CUDA недоступна");
            box.setText(QString("Не удалось запустить сеть на видеокарте (CUDA):\n%1")
                            .arg(QString::fromStdString(err)));
            auto* setup_btn = box.addButton("Найти / скачать CUDA…", QMessageBox::AcceptRole);
            box.addButton("Закрыть", QMessageBox::RejectRole);
            box.exec();
            if (box.clickedButton() == setup_btn) {
                open_cuda_setup_dialog(false);
            }
            return;
        }
        QMessageBox::critical(this, "Сеть",
                              QString("Не удалось загрузить %1:\n%2")
                                  .arg(path, QString::fromStdString(err)));
        return;
    }
    net_.set_batch_size(net_.recommended_batch_size());
    net_path_value_ = path;
    net_path_->setText(path);
    tree_.clear();
    snapshots_.clear();
    evals_.clear();
    update_net_label();
    setWindowTitle(QString("Capablanca AI — %1").arg(QFileInfo(path).fileName()));
    save_settings();

    if (net_.on_gpu()) {
        status_->setText(QString("Сеть загружена (CUDA). Пробел — запустить анализ (первый "
                                 "поиск собирает ядра до минуты)"));
    } else if (net_.on_npu()) {
        status_->setText(QString("Сеть загружена (%1, batch=%2). Пробел — запустить анализ "
                                 "(первый запуск компилирует граф в кеш NPU)")
                             .arg(QString::fromStdString(net_.description()))
                             .arg(net_.recommended_batch_size()));
    } else {
        status_->setText(QString("Сеть загружена (CPU). Пробел — запустить анализ"));
        if (dev == "auto") {
            QTimer::singleShot(250, this, &MainWindow::maybe_prompt_cuda_download);
        }
    }

    if (pending_analysis_ && !in_game()) {
        pending_analysis_ = false;
        analyze_btn_->setChecked(true);
        analyze_btn_->setText("⏸ Стоп");
    }
    refresh_position();
}

void MainWindow::update_net_label() {
    if (use_fsf()) {
        if (fsf_ && fsf_->running()) {
            const QString eval_tag = fsf_->nnue_active()
                                         ? ("NNUE · " + fsf_->nnue_loaded_file())
                                         : QStringLiteral("HCE (без NNUE)");
            net_label_->setText(QString("%1 · %2").arg(fsf_->engine_name(), eval_tag));
        } else {
            net_label_->setText("Stockfish не запущен");
        }
        if (backend_label_) {
            const bool nn = fsf_ && fsf_->nnue_active();
            backend_label_->setText(nn ? "→ FSF NNUE" : "→ FSF CPU");
            backend_label_->setStyleSheet(
                QString("color: %1;").arg(nn ? theme::FG : theme::FG_DIM));
        }
        return;
    }

    if (!net_.loaded()) {
        net_label_->setText("сеть не загружена");
        if (backend_label_) {
            backend_label_->setText("—");
            backend_label_->setStyleSheet(QString("color: %1;").arg(theme::FG_DIM));
        }
        return;
    }
    const QString desc = QString::fromStdString(net_.description());
    net_label_->setText(QString("%1 · %2").arg(QFileInfo(net_path_value_).fileName(), desc));
    if (backend_label_) {
        backend_label_->setText(QString("→ %1").arg(desc));
        const bool accel = net_.on_gpu() || net_.on_npu();
        backend_label_->setStyleSheet(
            QString("color: %1;").arg(accel ? theme::FG : theme::FG_DIM));
    }
}

bool MainWindow::active_engine_ready() const {
    return use_fsf() ? (fsf_ && fsf_->running()) : net_.loaded();
}

FsfConfig MainWindow::current_fsf_config() const {
    FsfConfig cfg;
    cfg.binary_path = fsf_bin_path_;
    cfg.nnue_path = fsf_nnue_path_;
    cfg.threads = fsf_threads_;
    cfg.hash_mb = fsf_hash_mb_;
    cfg.multipv = fsf_multipv_;
    cfg.skill_level = fsf_skill_;
    cfg.limit_strength = fsf_limit_elo_;
    cfg.uci_elo = fsf_elo_;
    return cfg;
}

bool MainWindow::ensure_fsf_started(bool show_error) {
    if (!fsf_) return false;
    if (fsf_->running()) return true;
    if (fsf_bin_path_.isEmpty() || !QFileInfo::exists(fsf_bin_path_)) {
        fsf_bin_path_ = FsfEngine::detect_binary();
        if (fsf_bin_edit_) fsf_bin_edit_->setText(fsf_bin_path_);
    }
    if (fsf_nnue_path_.isEmpty() || !QFileInfo::exists(fsf_nnue_path_)) {
        fsf_nnue_path_ = FsfEngine::detect_nnue();
        if (fsf_nnue_edit_) fsf_nnue_edit_->setText(fsf_nnue_path_);
    }
    QString err;
    const bool ok = fsf_->start(current_fsf_config(), &err);
    refresh_fsf_status();
    update_net_label();
    if (!ok && show_error && !headless_) {
        QMessageBox::warning(
            this, "Fairy-Stockfish",
            (err.isEmpty() ? QStringLiteral("Fairy-Stockfish не найден.") : err) +
                "\n\nОткройте вкладку «Настройки» → «Скачать FSF 14 LB» и «Скачать NNUE».");
    }
    return ok;
}

void MainWindow::apply_fsf_settings(bool restart_if_needed) {
    if (!fsf_) return;
    const FsfConfig cfg = current_fsf_config();
    if (restart_if_needed && !cfg.binary_path.isEmpty() && QFileInfo::exists(cfg.binary_path)) {
        QString err;
        fsf_->start(cfg, &err);
        if (!err.isEmpty()) status_->setText(err);
    } else if (fsf_->running()) {
        fsf_->update_config(cfg);
    }
    refresh_fsf_status();
    update_net_label();
    if (use_fsf()) {
        snapshots_.clear();
        refresh_position();
    }
}

void MainWindow::refresh_fsf_status() {
    if (!fsf_status_label_) return;
    const bool has_bin = !fsf_bin_path_.isEmpty() && QFileInfo::exists(fsf_bin_path_);
    const bool has_nnue = !fsf_nnue_path_.isEmpty() && QFileInfo::exists(fsf_nnue_path_);
    if (!has_bin) {
        fsf_status_label_->setText(
            "<span style='color:#e0932b; font-weight:bold;'>⚠ Не установлен</span> — "
            "нажмите «Скачать FSF 14 LB» или укажите путь к бинарнику");
        return;
    }
    if (fsf_ && fsf_->running()) {
        if (fsf_->nnue_active()) {
            fsf_status_label_->setText(
                QString("<span style='color:#4cc96d; font-weight:bold;'>✓ Готов (NNUE)</span> — %1 · %2")
                    .arg(fsf_->engine_name().toHtmlEscaped(),
                         fsf_->nnue_loaded_file().toHtmlEscaped()));
        } else if (has_nnue) {
            fsf_status_label_->setText(
                QString("<span style='color:#4cc96d; font-weight:bold;'>✓ Запущен</span> — %1 · NNUE подключена (%2)")
                    .arg(fsf_->engine_name().toHtmlEscaped(),
                         QFileInfo(fsf_nnue_path_).fileName().toHtmlEscaped()));
        } else {
            fsf_status_label_->setText(
                QString("<span style='color:#e0932b; font-weight:bold;'>✓ Запущен (HCE, без NNUE)</span> — %1. "
                        "Скачайте NNUE для максимальной силы.")
                    .arg(fsf_->engine_name().toHtmlEscaped()));
        }
    } else if (has_nnue) {
        fsf_status_label_->setText(
            QString("<span style='color:#4cc96d; font-weight:bold;'>✓ Найден + NNUE</span> — %1 · %2")
                .arg(QFileInfo(fsf_bin_path_).fileName().toHtmlEscaped(),
                     QFileInfo(fsf_nnue_path_).fileName().toHtmlEscaped()));
    } else {
        fsf_status_label_->setText(
            QString("<span style='color:#e0932b; font-weight:bold;'>✓ Бинарник найден (без NNUE)</span> — %1")
                .arg(QFileInfo(fsf_bin_path_).fileName().toHtmlEscaped()));
    }
}

void MainWindow::on_engine_changed(int index) {
    engine_kind_ = (index == 1) ? EngineKind::Stockfish : EngineKind::NeuralNet;
    stop_search();
    snapshots_.clear();
    has_hint_ = false;
    if (use_fsf()) {
        ensure_fsf_started(!headless_);
        if (fsf_ && fsf_->running()) {
            const QString eval_tag = fsf_->nnue_active() ? "NNUE" : "HCE";
            setWindowTitle(QString("Capablanca AI — %1 (%2)").arg(fsf_->engine_name(), eval_tag));
        } else {
            setWindowTitle("Capablanca AI — Stockfish");
        }
    } else {
        setWindowTitle(net_.loaded()
                           ? QString("Capablanca AI — %1").arg(QFileInfo(net_path_value_).fileName())
                           : QStringLiteral("Capablanca AI — анализатор"));
    }
    update_net_label();
    save_settings();
    refresh_position();
}

void MainWindow::download_latest_net() {
    status_->setText("Ищу последний релиз…");
    sync_->fetch_latest();
}

// ───────────────────────────────── CUDA ───────────────────────────────────

std::vector<std::string> MainWindow::collect_extra_cuda_dirs() const {
    std::vector<std::string> dirs;
    auto push_dir = [&](const QString& d) {
        if (d.isEmpty()) return;
        const QString clean = QDir::cleanPath(d);
        if (!QFileInfo(clean).isDir()) return;
        const std::string s = clean.toStdString();
        if (std::find(dirs.begin(), dirs.end(), s) == dirs.end()) dirs.push_back(s);
    };
    auto push_venv_site_packages = [&](const QString& venv_root) {
        if (venv_root.isEmpty() || !QFileInfo(venv_root).isDir()) return;
#ifdef Q_OS_WIN
        push_dir(venv_root + "/Lib/site-packages");
#else
        QDir lib_dir(venv_root + "/lib");
        if (lib_dir.exists()) {
            const QStringList pys = lib_dir.entryList({"python*"}, QDir::Dirs | QDir::NoDotAndDotDot);
            for (const QString& py : pys) {
                push_dir(lib_dir.filePath(py + "/site-packages"));
            }
        }
#endif
    };

    if (!cuda_custom_dir_.isEmpty()) {
        push_dir(cuda_custom_dir_);
        push_venv_site_packages(cuda_custom_dir_);
    }
    push_dir(NetSync::cuda_cache_dir());

    // Python venv from TrainerTab (if configured as a virtualenv) or local repo venv.
    if (trainer_) {
        const QString py = trainer_->python_path();
        if (!py.isEmpty() && QFileInfo::exists(py)) {
            QDir bin_dir(QFileInfo(py).absolutePath());
            if (bin_dir.cdUp() && QFileInfo::exists(bin_dir.filePath("pyvenv.cfg"))) {
                push_venv_site_packages(bin_dir.absolutePath());
            }
        }
    }
    const QString app_dir = QCoreApplication::applicationDirPath();
    const QString cwd = QDir::currentPath();
    for (const QString& cand :
         {cwd + "/venv", app_dir + "/venv", app_dir + "/../venv", app_dir + "/../../venv"}) {
        if (QFileInfo::exists(cand + "/pyvenv.cfg")) push_venv_site_packages(cand);
    }
    return dirs;
}

QString MainWindow::preferred_cuda_provider_install_dir() const {
    const QString ort_dir = QString::fromStdString(Net::ort_library_dir());
    if (!ort_dir.isEmpty() && QFileInfo(ort_dir).isDir() && QFileInfo(ort_dir).isWritable()) {
        return ort_dir;
    }
#ifdef Q_OS_WIN
    const QString app_lib = QCoreApplication::applicationDirPath();
#else
    const QString app_lib = QCoreApplication::applicationDirPath() + "/lib";
#endif
    if (QFileInfo(app_lib).isDir() && QFileInfo(app_lib).isWritable()) {
        return app_lib;
    }
    return NetSync::cuda_cache_dir();
}

CudaDiagnostics MainWindow::run_cuda_probe(bool force_refresh) {
    Net::set_cuda_search_dirs(collect_extra_cuda_dirs());
    CudaDiagnostics diag = Net::probe_cuda({}, force_refresh);

    if (force_refresh) {
        nvidia_smi_checked_ = false;
        cached_nvidia_smi_gpu_.clear();
        cached_nvidia_smi_drv_.clear();
    }
    if (diag.gpu_name.empty()) {
        if (!nvidia_smi_checked_) {
            nvidia_smi_checked_ = true;
            QProcess proc;
            proc.start("nvidia-smi", {"--query-gpu=name,driver_version", "--format=csv,noheader"});
            if (proc.waitForStarted(800) && proc.waitForFinished(1500) &&
                proc.exitStatus() == QProcess::NormalExit && proc.exitCode() == 0) {
                const QString line = QString::fromLocal8Bit(proc.readAllStandardOutput())
                                         .split('\n', Qt::SkipEmptyParts)
                                         .value(0)
                                         .trimmed();
                if (!line.isEmpty()) {
                    const QStringList parts = line.split(',');
                    cached_nvidia_smi_gpu_ = parts.value(0).trimmed();
                    cached_nvidia_smi_drv_ = parts.value(1).trimmed();
                }
            }
        }
        if (!cached_nvidia_smi_gpu_.isEmpty()) {
            diag.has_nvidia_gpu = true;
            diag.gpu_name = cached_nvidia_smi_gpu_.toStdString();
            if (diag.driver_version.empty() && !cached_nvidia_smi_drv_.isEmpty()) {
                diag.driver_version = cached_nvidia_smi_drv_.toStdString();
            }
        }
    }
    return diag;
}

void MainWindow::refresh_cuda_status(bool force_refresh) {
    const CudaDiagnostics diag = run_cuda_probe(force_refresh);
    if (!cuda_status_label_) return;

    if (diag.ready()) {
        const QString gpu = diag.gpu_name.empty() ? QStringLiteral("NVIDIA GPU")
                                                  : QString::fromStdString(diag.gpu_name);
        cuda_status_label_->setText(
            QString("<span style='color:#4cc96d; font-weight:bold;'>✓ Готова</span> — %1 "
                    "(CUDA 12 + cuDNN 9 + ORT провайдер найдены)")
                .arg(gpu.toHtmlEscaped()));
    } else if (diag.has_nvidia_gpu) {
        QStringList miss;
        if (!diag.has_nvidia_driver) miss << "драйвер NVIDIA";
        if (!diag.has_cuda12_runtime) {
            miss << (diag.has_cuda13_only ? "CUDA 12 (найдена только CUDA 13)" : "CUDA 12");
        }
        if (!diag.has_cudnn9) miss << "cuDNN 9";
        if (!diag.has_ort_cuda_provider) miss << "ORT CUDA-провайдер";
        const QString gpu = diag.gpu_name.empty() ? QStringLiteral("NVIDIA")
                                                  : QString::fromStdString(diag.gpu_name);
        cuda_status_label_->setText(
            QString("<span style='color:#e0932b; font-weight:bold;'>⚠ Не настроена</span> — "
                    "видеокарта %1 найдена, но не хватает: %2")
                .arg(gpu.toHtmlEscaped(), miss.join(", ").toHtmlEscaped()));
    } else {
        cuda_status_label_->setText(
            QString("<span style='color:%1;'>Видеокарта NVIDIA не обнаружена</span>")
                .arg(theme::FG_DIM));
    }
}

void MainWindow::open_cuda_setup_dialog(bool allow_suppress) {
    CudaSetupDialog dlg(
        sync_,
        [this](bool force) { return run_cuda_probe(force); },
        preferred_cuda_provider_install_dir(),
        allow_suppress,
        this);

    connect(&dlg, &CudaSetupDialog::custom_dir_selected, this, [this](const QString& dir) {
        cuda_custom_dir_ = dir;
        if (cuda_dir_edit_) cuda_dir_edit_->setText(dir);
        save_settings();
    });
    connect(&dlg, &CudaSetupDialog::activate_cuda_requested, this, [this] {
        refresh_cuda_status(true);
        if (device_) {
            const int cur = device_->currentIndex();
            const QString id = kDeviceIds.value(cur, "auto");
            if (id != "auto" && id != "cuda") {
                device_->setCurrentIndex(1);  // cuda
                return;
            }
        }
        if (!net_path_value_.isEmpty() && QFileInfo::exists(net_path_value_)) {
            set_net(net_path_value_);
        }
    });

    dlg.exec();
    if (allow_suppress && dlg.suppress_future_prompts()) {
        suppress_cuda_prompt_ = true;
        save_settings();
    }
    refresh_cuda_status(false);
}

void MainWindow::maybe_prompt_cuda_download() {
    if (headless_ || suppress_cuda_prompt_ || cuda_prompted_this_run_) return;
    if (net_.on_gpu()) return;
    const QString dev = device_ ? kDeviceIds.value(device_->currentIndex(), "auto") : "auto";
    if (dev == "cpu") return;

    const CudaDiagnostics diag = run_cuda_probe(false);
    if (!diag.has_nvidia_gpu || diag.ready()) return;

    cuda_prompted_this_run_ = true;
    open_cuda_setup_dialog(true);
}

// ─────────────────────────────── Settings ─────────────────────────────────

void MainWindow::load_settings() {
    QSettings s;
    s.beginGroup("gui");
    net_path_value_ = s.value("net").toString();
    if (!net_path_value_.isEmpty() && !QFileInfo::exists(net_path_value_))
        net_path_value_.clear();
    net_path_->setText(net_path_value_);
    const int dev = std::clamp(s.value("device", 0).toInt(), 0,
                               static_cast<int>(kDeviceIds.size()) - 1);
    device_->setCurrentIndex(dev);
    device_big_->setCurrentIndex(dev);
    chk_hints_->setChecked(s.value("hints", true).toBool());
    spin_analysis_->setValue(s.value("analysis_sims", 0).toInt());
    spin_play_->setValue(s.value("play_sims", 1200).toInt());
    spin_shallow_->setValue(s.value("shallow_sims", 240).toInt());
    spin_cpuct_->setValue(s.value("cpuct", 1000).toInt());
    spin_contempt_->setValue(s.value("contempt", 0).toInt());
    flipped_ = s.value("flipped", false).toBool();
    tc_index_ = std::clamp(s.value("time_control", 0).toInt(), 0, kTimeControlCount - 1);
    if (time_control_) {
        QSignalBlocker b(time_control_);
        time_control_->setCurrentIndex(tc_index_);
    }
    archive_dir_ = s.value("archive", "").toString();
    const int variant = s.value("variant", 0).toInt();
    if (variant == 1) start_fen_ = kGothicFen;
    if (!archive_dir_.isEmpty()) {
        const QString want = (variant == 1) ? "archive_gothic" : "archive";
        if (!archive_dir_.endsWith("/" + want)) {
            QDir d(archive_dir_);
            d.cdUp();
            if (QFileInfo(d.filePath(want)).isDir()) archive_dir_ = d.filePath(want);
        }
    }
    archive_path_->setText(archive_dir_);
    cuda_custom_dir_ = s.value("cuda_custom_dir", "").toString();
    if (cuda_dir_edit_) cuda_dir_edit_->setText(cuda_custom_dir_);
    suppress_cuda_prompt_ = s.value("suppress_cuda_prompt", false).toBool();

    const int eng_idx = std::clamp(s.value("engine_kind", 0).toInt(), 0, 1);
    engine_kind_ = (eng_idx == 1) ? EngineKind::Stockfish : EngineKind::NeuralNet;
    if (engine_combo_) {
        QSignalBlocker b(engine_combo_);
        engine_combo_->setCurrentIndex(eng_idx);
    }
    fsf_bin_path_ = s.value("fsf_bin", "").toString();
    if (fsf_bin_edit_) fsf_bin_edit_->setText(fsf_bin_path_);
    fsf_nnue_path_ = s.value("fsf_nnue", "").toString();
    if (fsf_nnue_edit_) fsf_nnue_edit_->setText(fsf_nnue_path_);
    fsf_threads_ = std::clamp(s.value("fsf_threads", fsf_threads_).toInt(), 1, 64);
    fsf_hash_mb_ = std::clamp(s.value("fsf_hash", 128).toInt(), 16, 4096);
    fsf_multipv_ = std::clamp(s.value("fsf_multipv", 5).toInt(), 1, 10);
    fsf_movetime_ms_ = std::clamp(s.value("fsf_movetime", 800).toInt(), 50, 30000);
    fsf_skill_ = std::clamp(s.value("fsf_skill", 20).toInt(), -20, 20);
    fsf_limit_elo_ = s.value("fsf_limit_elo", false).toBool();
    fsf_elo_ = std::clamp(s.value("fsf_elo", 2000).toInt(), 500, 2850);
    if (spin_fsf_threads_) { QSignalBlocker b(spin_fsf_threads_); spin_fsf_threads_->setValue(fsf_threads_); }
    if (spin_fsf_hash_) { QSignalBlocker b(spin_fsf_hash_); spin_fsf_hash_->setValue(fsf_hash_mb_); }
    if (spin_fsf_multipv_) { QSignalBlocker b(spin_fsf_multipv_); spin_fsf_multipv_->setValue(fsf_multipv_); }
    if (spin_fsf_movetime_) { QSignalBlocker b(spin_fsf_movetime_); spin_fsf_movetime_->setValue(fsf_movetime_ms_); }
    if (spin_fsf_skill_) {
        QSignalBlocker b(spin_fsf_skill_);
        spin_fsf_skill_->setValue(fsf_skill_);
        spin_fsf_skill_->setEnabled(!fsf_limit_elo_);
    }
    if (chk_fsf_limit_elo_) { QSignalBlocker b(chk_fsf_limit_elo_); chk_fsf_limit_elo_->setChecked(fsf_limit_elo_); }
    if (spin_fsf_elo_) {
        QSignalBlocker b(spin_fsf_elo_);
        spin_fsf_elo_->setValue(fsf_elo_);
        spin_fsf_elo_->setEnabled(fsf_limit_elo_);
    }

    piece_style_index_ = std::clamp(s.value("piece_style", 0).toInt(), 0, 1);
    if (piece_style_combo_) {
        QSignalBlocker b(piece_style_combo_);
        piece_style_combo_->setCurrentIndex(piece_style_index_);
    }
    s.endGroup();
}

void MainWindow::save_settings() {
    QSettings s;
    s.beginGroup("gui");
    if (!net_path_value_.isEmpty()) s.setValue("net", net_path_value_);
    s.setValue("device", device_->currentIndex());
    s.setValue("hints", chk_hints_->isChecked());
    s.setValue("analysis_sims", spin_analysis_->value());
    s.setValue("play_sims", spin_play_->value());
    s.setValue("shallow_sims", spin_shallow_->value());
    s.setValue("cpuct", spin_cpuct_->value());
    s.setValue("contempt", spin_contempt_->value());
    s.setValue("flipped", flipped_);
    s.setValue("time_control", tc_index_);
    if (!archive_dir_.isEmpty()) s.setValue("archive", archive_dir_);
    s.setValue("variant", variant_ ? variant_->currentIndex() : 0);
    s.setValue("cuda_custom_dir", cuda_custom_dir_);
    s.setValue("suppress_cuda_prompt", suppress_cuda_prompt_);
    s.setValue("engine_kind", engine_kind_ == EngineKind::Stockfish ? 1 : 0);
    s.setValue("fsf_bin", fsf_bin_path_);
    s.setValue("fsf_nnue", fsf_nnue_path_);
    s.setValue("fsf_threads", fsf_threads_);
    s.setValue("fsf_hash", fsf_hash_mb_);
    s.setValue("fsf_multipv", fsf_multipv_);
    s.setValue("fsf_movetime", fsf_movetime_ms_);
    s.setValue("fsf_skill", fsf_skill_);
    s.setValue("fsf_limit_elo", fsf_limit_elo_);
    s.setValue("fsf_elo", fsf_elo_);
    s.setValue("piece_style", piece_style_index_);
    s.endGroup();
}
