#include "trainertab.h"

#include <QComboBox>
#include <QCoreApplication>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPainter>
#include <QPainterPath>
#include <QPlainTextEdit>
#include <QProcess>
#include <QPushButton>
#include <QRegularExpression>
#include <QSettings>
#include <QSpinBox>
#include <QSplitter>
#include <QStandardPaths>
#include <QTextCursor>
#include <QVBoxLayout>

#include "theme.h"

namespace {

// Architecture line of the 8.0-T (Smolgen-128) run; the presets below only differ in scale.
const char* kArchFlags =
    "--channels 384 --res-blocks 10 --transformer-blocks 10 --transformer-heads 12 "
    "--ffn-mult 4 --swiglu --qk-norm --rmsnorm --no-qkv-bias --abs-pos-embed "
    "--wide-value --attn-policy --smolgen 128 --mcts-batch 16 --selfplay-groups 2 "
    "--mcts-parallel-sims 8 --fast-simulations 500 --fast-sim-fraction 0.0 "
    "--no-playout-cap --c-puct 1.745 --temperature 0.9 --temperature-moves 12 "
    "--temperature-late 0.0 --no-entropy-temp-ctrl --opening-plies 2 "
    "--batch-size 256 --buffer-max 1000000 --buffer-min-to-train 120000 "
    "--ema-start-iter 1 --ema-window-iters 10 --no-value-balance --value-q-weight 0.25 "
    "--mlh-loss-weight 0.02 --future-loss-weight 0.0 --park-tail --kld-min-sims-frac 0.75 "
    "--resign-wdl-threshold 0.95 --resign-playthrough 0.05 --compile-inference default "
    "--rust-eval-cache 131072";

const char* kSmallFlags =
    "--channels 128 --res-blocks 6 --transformer-blocks 2 --transformer-heads 8 "
    "--batch-size 128 --mcts-batch 8 --selfplay-groups 1 "
    "--fast-simulations 16 --compile-inference none --no-value-balance";

}  // namespace

LossChart::LossChart(QWidget* parent) : QWidget(parent) {
    setMinimumHeight(120);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
}

void LossChart::add_point(double loss) {
    if (pts_.size() > 4000) pts_.removeFirst();
    pts_.push_back(loss);
    update();
}

void LossChart::clear() {
    pts_.clear();
    caption_ = "потерь пока нет";
    update();
}

void LossChart::set_caption(const QString& text) {
    caption_ = text;
    update();
}

void LossChart::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.fillRect(rect(), QColor(theme::BG2));
    p.setPen(QPen(QColor(theme::BORDER), 1));
    p.drawRect(rect().adjusted(0, 0, -1, -1));

    if (pts_.size() < 2) {
        p.setPen(QColor(theme::FG_DIM));
        p.drawText(rect(), Qt::AlignCenter, "График потерь появится с первым шагом");
        return;
    }

    double lo = pts_[0], hi = pts_[0];
    for (double v : pts_) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    if (hi - lo < 1e-9) hi = lo + 1e-9;
    const double pad = 8.0;
    QRectF area = rect().adjusted(pad, pad, -pad, -pad - 14);

    QPainterPath path;
    for (int i = 0; i < pts_.size(); ++i) {
        double x = area.left() + area.width() * i / std::max<qsizetype>(1, pts_.size() - 1);
        double y = area.bottom() - area.height() * (pts_[i] - lo) / (hi - lo);
        if (i == 0)
            path.moveTo(x, y);
        else
            path.lineTo(x, y);
    }
    p.setPen(QPen(QColor(theme::ACCENT), 1.6));
    p.drawPath(path);

    p.setPen(QColor(theme::FG_DIM));
    p.drawText(QRectF(pad, rect().bottom() - 14, width() - 2 * pad, 14),
               Qt::AlignLeft | Qt::AlignVCenter,
               QString("%1 · %2 … %3").arg(caption_).arg(lo, 0, 'f', 3).arg(hi, 0, 'f', 3));
}

TrainerTab::TrainerTab(QWidget* parent) : QWidget(parent) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(8, 8, 8, 8);
    root->setSpacing(8);

    auto* box = new QGroupBox("Запуск обучения");
    auto* form = new QFormLayout(box);
    form->setLabelAlignment(Qt::AlignRight);

    preset_ = new QComboBox();
    preset_->addItem("Продолжить линию (8.0-T, 384x10 + Smolgen-128)", "v11b");
    preset_->addItem("Новый цикл с нуля (8.0-T, 384x10 + Smolgen-128)", "fresh");
    preset_->addItem("Быстрый тест на процессоре", "quick");
    form->addRow("Пресет", preset_);

    python_edit_ = new QLineEdit(guess_python());
    python_edit_->setToolTip("Интерпретатор с установленным PyTorch");
    form->addRow("Python", python_edit_);

    QString default_dir;
    for (const QString& rel : {"../python_src", "../../python_src", "../"}) {
        const QString p = QDir::cleanPath(QCoreApplication::applicationDirPath() + "/" + rel);
        if (QFileInfo::exists(p + "/train.py")) { default_dir = p; break; }
    }
    dir_edit_ = new QLineEdit(default_dir);
    dir_edit_->setToolTip("Каталог python_src, в котором лежит train.py");
    dir_edit_->setPlaceholderText("путь к python_src");
    form->addRow("Каталог обучения", dir_edit_);

    ckpt_edit_ = new QLineEdit("checkpoints_gui");
    ckpt_edit_->setToolTip("Куда писать чекпоинты (относительно каталога обучения)");
    form->addRow("Чекпоинты", ckpt_edit_);

    auto* grid = new QWidget();
    auto* row1 = new QHBoxLayout(grid);
    row1->setContentsMargins(0, 0, 0, 0);
    auto add_spin = [&](const QString& label, int lo, int hi, int val, const QString& tip) {
        auto* l = new QLabel(label);
        l->setToolTip(tip);
        auto* s = new QSpinBox();
        s->setRange(lo, hi);
        s->setValue(val);
        s->setKeyboardTracking(false);
        s->setToolTip(tip);
        row1->addWidget(l);
        row1->addWidget(s);
        return s;
    };
    iters_ = add_spin("итераций", 1, 100000, 60, "Сколько итераций self-play + обучения выполнить");
    games_ = add_spin("партий", 1, 5000, 256, "Партий за итерацию");
    sims_ = add_spin("симуляций", 8, 20000, 500, "Симуляций на ход в self-play");
    train_steps_ = add_spin("шагов", 1, 5000, 80, "Шагов оптимизатора за итерацию");
    save_every_ = add_spin("сохранять каждые", 1, 1000, 5, "Период сохранения чекпоинтов");
    row1->addStretch();
    form->addRow("Режим", grid);

    lr_ = new QDoubleSpinBox();
    lr_->setDecimals(6);
    lr_->setRange(1e-6, 1e-2);
    lr_->setSingleStep(1e-5);
    lr_->setValue(2e-5);
    form->addRow("Learning rate", lr_);

    extra_ = new QLineEdit();
    extra_->setPlaceholderText("дополнительные флаги train.py, например --reset-optimizer");
    form->addRow("Доп. флаги", extra_);

    root->addWidget(box);

    auto* buttons = new QHBoxLayout();
    start_btn_ = new QPushButton("▶ Запустить обучение");
    start_btn_->setObjectName("primary");
    stop_btn_ = new QPushButton("■ Остановить");
    stop_btn_->setEnabled(false);
    buttons->addWidget(start_btn_);
    buttons->addWidget(stop_btn_);
    state_ = new QLabel("остановлено");
    state_->setStyleSheet(QString("color: %1;").arg(theme::FG_DIM));
    buttons->addWidget(state_);
    buttons->addStretch();
    root->addLayout(buttons);

    auto* split = new QSplitter(Qt::Vertical);
    chart_ = new LossChart();
    log_ = new QPlainTextEdit();
    log_->setReadOnly(true);
    log_->setMaximumBlockCount(5000);
    log_->setStyleSheet("font-family: monospace;");
    split->addWidget(chart_);
    split->addWidget(log_);
    split->setStretchFactor(1, 2);
    split->setSizes({220, 380});
    root->addWidget(split, 1);

    proc_ = new QProcess(this);
    proc_->setProcessChannelMode(QProcess::MergedChannels);
    connect(proc_, &QProcess::readyRead, this, &TrainerTab::on_output);
    connect(proc_, &QProcess::finished, this, &TrainerTab::on_finished);
    connect(start_btn_, &QPushButton::clicked, this, &TrainerTab::start);
    connect(stop_btn_, &QPushButton::clicked, this, &TrainerTab::stop);
    connect(preset_, &QComboBox::currentIndexChanged, this, [this](int) {
        if (preset_->currentData().toString() == "quick") {
            games_->setValue(32);
            sims_->setValue(64);
            train_steps_->setValue(40);
        } else {
            games_->setValue(256);
            sims_->setValue(500);
            train_steps_->setValue(80);
            lr_->setValue(2e-5);
        }
    });

    load_settings();
}

QString TrainerTab::python_path() const { return python_edit_->text().trimmed(); }
QString TrainerTab::train_dir() const { return dir_edit_->text().trimmed(); }

TrainerTab::~TrainerTab() {
    if (proc_ && proc_->state() != QProcess::NotRunning) {
        proc_->terminate();
        proc_->waitForFinished(5000);
    }
}

QString TrainerTab::guess_python() const {
    const QString root = QDir(QCoreApplication::applicationDirPath()).absolutePath();
    for (const QString& rel : {"../venv/bin/python", "../../venv/bin/python",
                               "../venv/Scripts/python.exe", "../../venv/Scripts/python.exe"}) {
        const QString p = QDir::cleanPath(root + "/" + rel);
        if (QFileInfo::exists(p)) return p;
    }
#if defined(Q_OS_WIN)
    return "python.exe";
#else
    return "python3";
#endif
}

void TrainerTab::start() {
    if (proc_->state() != QProcess::NotRunning) return;
    QString error;
    const QString cmd = build_command(&error);
    if (cmd.isEmpty()) {
        QMessageBox::warning(this, "Обучение", error);
        return;
    }
    log_->clear();
    chart_->clear();
    buffer_.clear();
    append_log("$ " + cmd + "\n\n");

    const QStringList parts = QProcess::splitCommand(cmd);
    if (parts.isEmpty()) return;
    proc_->setWorkingDirectory(dir_edit_->text());
    proc_->start(parts.first(), parts.mid(1));
    if (!proc_->waitForStarted(5000)) {
        QMessageBox::critical(this, "Обучение", "Процесс не запустился: " + proc_->errorString());
        return;
    }
    start_btn_->setEnabled(false);
    stop_btn_->setEnabled(true);
    state_->setText("обучение идёт");
    save_settings();
}

void TrainerTab::stop() {
    if (proc_->state() == QProcess::NotRunning) return;
    // train.py saves latest.pth on SIGTERM, so a polite terminate is enough.
    state_->setText("останавливаю…");
    proc_->terminate();
    if (!proc_->waitForFinished(20000)) proc_->kill();
}

QString TrainerTab::build_command(QString* error) const {
    const QString py = python_edit_->text().trimmed();
    const QString dir = dir_edit_->text().trimmed();
    if (py.isEmpty()) {
        *error = "Укажите интерпретатор Python с PyTorch";
        return {};
    }
    if (dir.isEmpty() || !QFileInfo::exists(dir + "/train.py")) {
        *error = "В каталоге обучения нет train.py";
        return {};
    }

    const QString preset = preset_->currentData().toString();
    QStringList flags;
    if (preset == "quick") {
        flags << QString(kSmallFlags).split(' ');
    } else {
        flags << QString(kArchFlags).split(' ');
        if (preset == "v11b") {
            // Resuming a finished cycle: the cosine hit its floor at 1e-5, so the
            // optimizer state has to be recycled or the arm learns nothing.
            flags << "--reset-optimizer" << "--reset-scheduler";
        }
    }

    const int sims_val = (preset == "quick") ? std::min(sims_->value(), 128) : sims_->value();
    flags << "--max-iters" << QString::number(iters_->value()) << "--games"
          << QString::number(games_->value()) << "--simulations"
          << QString::number(sims_val) << "--train-steps"
          << QString::number(train_steps_->value()) << "--lr"
          << QString::number(lr_->value(), 'g', 6) << "--save-every"
          << QString::number(save_every_->value()) << "--checkpoint-dir"
          << ckpt_edit_->text().trimmed();

    if (!extra_->text().trimmed().isEmpty()) flags << QString(extra_->text()).split(' ', Qt::SkipEmptyParts);

    return py + " -u train.py " + flags.join(' ');
}

void TrainerTab::append_log(const QString& text) {
    log_->moveCursor(QTextCursor::End);
    log_->insertPlainText(text);
    log_->moveCursor(QTextCursor::End);
}

void TrainerTab::on_output() {
    buffer_ += QString::fromLocal8Bit(proc_->readAll());
    int nl;
    static const QRegularExpression iter_re("Итерация\\s+(\\d+):\\s+([0-9.]+)s");
    static const QRegularExpression pol_re("policy_loss\\s*=\\s*([0-9.]+)");
    static const QRegularExpression val_re("value_loss\\s*=\\s*([0-9.]+)");
    while ((nl = buffer_.indexOf('\n')) >= 0) {
        const QString line = buffer_.left(nl);
        buffer_.remove(0, nl + 1);
        append_log(line + "\n");
        auto m = iter_re.match(line);
        if (m.hasMatch()) {
            state_->setText(QString("итерация %1 · %2 c").arg(m.captured(1), m.captured(2)));
            // The per-iteration summary closes a block: flush the loss point.
            continue;
        }
        m = pol_re.match(line);
        if (m.hasMatch()) {
            chart_->add_point(m.captured(1).toDouble());
            chart_->set_caption("policy loss");
            continue;
        }
        m = val_re.match(line);
        if (m.hasMatch()) state_->setText(QString("итерация · value loss %1").arg(m.captured(1)));
    }
}

void TrainerTab::on_finished(int code) {
    start_btn_->setEnabled(true);
    stop_btn_->setEnabled(false);
    state_->setText(code == 0 ? "завершено" : QString("остановлено (код %1)").arg(code));
    append_log(QString("\n[процесс завершился, код %1]\n").arg(code));
}

void TrainerTab::save_settings() {
    QSettings s;
    s.beginGroup("trainer");
    s.setValue("python", python_edit_->text());
    s.setValue("dir", dir_edit_->text());
    s.setValue("ckpt", ckpt_edit_->text());
    s.setValue("preset", preset_->currentData());
    s.setValue("iters", iters_->value());
    s.setValue("games", games_->value());
    s.setValue("sims", sims_->value());
    s.setValue("steps", train_steps_->value());
    s.setValue("lr", lr_->value());
    s.setValue("save_every", save_every_->value());
    s.setValue("extra", extra_->text());
    s.endGroup();
}

void TrainerTab::load_settings() {
    QSettings s;
    s.beginGroup("trainer");
    python_edit_->setText(s.value("python", python_edit_->text()).toString());
    dir_edit_->setText(s.value("dir", dir_edit_->text()).toString());
    ckpt_edit_->setText(s.value("ckpt", ckpt_edit_->text()).toString());
    const QString preset = s.value("preset", "v11b").toString();
    for (int i = 0; i < preset_->count(); ++i)
        if (preset_->itemData(i).toString() == preset) preset_->setCurrentIndex(i);
    iters_->setValue(s.value("iters", iters_->value()).toInt());
    games_->setValue(s.value("games", games_->value()).toInt());
    sims_->setValue(s.value("sims", sims_->value()).toInt());
    train_steps_->setValue(s.value("steps", train_steps_->value()).toInt());
    lr_->setValue(s.value("lr", lr_->value()).toDouble());
    save_every_->setValue(s.value("save_every", save_every_->value()).toInt());
    extra_->setText(s.value("extra").toString());
    s.endGroup();
}
