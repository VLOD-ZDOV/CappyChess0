#include "cudadialog.h"

#include <QCheckBox>
#include <QCloseEvent>
#include <QDesktopServices>
#include <QFileDialog>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QProgressBar>
#include <QPushButton>
#include <QUrl>
#include <QVBoxLayout>

#include <algorithm>

#include "netsync.h"
#include "theme.h"

namespace {
constexpr const char* kCuda12DownloadUrl =
    "https://developer.nvidia.com/cuda-12-8-0-download-archive";
constexpr const char* kCudnn9DownloadUrl =
    "https://developer.nvidia.com/cudnn-downloads";

QString status_html(bool ok, const QString& text) {
    const QString col = ok ? QStringLiteral("#4cc96d") : QStringLiteral("#e86c57");
    const QString mark = ok ? QStringLiteral("✓") : QStringLiteral("✗");
    return QString("<span style='color:%1; font-weight:bold;'>%2</span> %3")
        .arg(col, mark, text.toHtmlEscaped());
}

QString compact_path(const std::string& p) {
    const QString s = QString::fromStdString(p);
    if (s.size() <= 62) return s;
    return QStringLiteral("…") + s.right(60);
}
}  // namespace

CudaSetupDialog::CudaSetupDialog(NetSync* sync,
                                 ProbeFn probe_fn,
                                 QString provider_install_dir,
                                 bool allow_suppress,
                                 QWidget* parent)
    : QDialog(parent),
      sync_(sync),
      probe_fn_(std::move(probe_fn)),
      provider_install_dir_(std::move(provider_install_dir)) {
    setWindowTitle("Поиск и загрузка CUDA");
    setMinimumWidth(640);

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(14, 14, 14, 12);
    root->setSpacing(10);

    banner_ = new QFrame();
    auto* blay = new QVBoxLayout(banner_);
    blay->setContentsMargins(10, 8, 10, 8);
    banner_lbl_ = new QLabel();
    banner_lbl_->setWordWrap(true);
    blay->addWidget(banner_lbl_);
    root->addWidget(banner_);

    auto* diag_box = new QGroupBox("Обнаруженные компоненты");
    auto* form = new QFormLayout(diag_box);
    form->setLabelAlignment(Qt::AlignLeft | Qt::AlignTop);
    form->setSpacing(6);

    auto make_row = [&]() {
        auto* l = new QLabel();
        l->setWordWrap(true);
        l->setTextFormat(Qt::RichText);
        l->setTextInteractionFlags(Qt::TextSelectableByMouse);
        return l;
    };
    row_gpu_ = make_row();
    row_cuda12_ = make_row();
    row_cudnn9_ = make_row();
    row_ort_ = make_row();
    form->addRow("Видеокарта NVIDIA:", row_gpu_);
    form->addRow("CUDA 12 Runtime:", row_cuda12_);
    form->addRow("cuDNN 9:", row_cudnn9_);
    form->addRow("ORT CUDA-провайдер:", row_ort_);
    root->addWidget(diag_box);

    auto* dl_box = new QGroupBox("Скачать или подключить CUDA");
    auto* dlay = new QVBoxLayout(dl_box);
    dlay->setContentsMargins(10, 12, 10, 10);
    dlay->setSpacing(8);

    auto* ort_row = new QHBoxLayout();
    btn_dl_ort_ = new QPushButton("⬇ Скачать ORT CUDA-провайдер (1.24.4)");
    btn_dl_ort_->setObjectName("primary");
    btn_dl_ort_->setFocusPolicy(Qt::NoFocus);
    btn_cancel_dl_ = new QPushButton("Отмена");
    btn_cancel_dl_->setFocusPolicy(Qt::NoFocus);
    btn_cancel_dl_->setVisible(false);
    ort_row->addWidget(btn_dl_ort_, 1);
    ort_row->addWidget(btn_cancel_dl_);
    dlay->addLayout(ort_row);

    progress_lbl_ = new QLabel();
    progress_lbl_->setWordWrap(true);
    progress_lbl_->setStyleSheet(QString("color: %1; font-size: 11px;").arg(theme::FG_DIM));
    progress_lbl_->setVisible(false);
    dlay->addWidget(progress_lbl_);

    progress_bar_ = new QProgressBar();
    progress_bar_->setTextVisible(true);
    progress_bar_->setVisible(false);
    dlay->addWidget(progress_bar_);

    auto* ext_row = new QHBoxLayout();
    btn_dl_cuda_ = new QPushButton("CUDA 12 (NVIDIA) ↗");
    btn_dl_cuda_->setToolTip("Открыть официальную страницу загрузки NVIDIA CUDA Toolkit 12.x");
    btn_dl_cuda_->setFocusPolicy(Qt::NoFocus);
    btn_dl_cudnn_ = new QPushButton("cuDNN 9 (NVIDIA) ↗");
    btn_dl_cudnn_->setToolTip("Открыть официальную страницу загрузки NVIDIA cuDNN 9.x");
    btn_dl_cudnn_->setFocusPolicy(Qt::NoFocus);
    btn_pick_dir_ = new QPushButton("Указать папку CUDA…");
    btn_pick_dir_->setFocusPolicy(Qt::NoFocus);
    ext_row->addWidget(btn_dl_cuda_, 1);
    ext_row->addWidget(btn_dl_cudnn_, 1);
    ext_row->addWidget(btn_pick_dir_);
    dlay->addLayout(ext_row);

    auto* tip = new QLabel();
    tip->setWordWrap(true);
    tip->setTextInteractionFlags(Qt::TextSelectableByMouse);
    tip->setStyleSheet(QString("color: %1; font-size: 11px;").arg(theme::FG_DIM));
#ifdef Q_OS_WIN
    tip->setText(
        "Для ускорения на видеокарте NVIDIA установите NVIDIA CUDA Toolkit 12.x и cuDNN 9.x "
        "(или укажите папку с DLL кнопкой выше), затем нажмите «Проверить снова».");
#else
    tip->setText(
        "Подсказка (Linux): приложение автоматически ищет CUDA 12 в системных папках, "
        "CUDA_PATH и Python venv из вкладки «Тренировка». Если в системе стоит только CUDA 13, "
        "можно доустановить CUDA 12 runtime в venv:\n"
        "pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12 "
        "nvidia-curand-cu12 nvidia-cudnn-cu12");
#endif
    dlay->addWidget(tip);
    root->addWidget(dl_box);

    auto* bottom = new QHBoxLayout();
    if (allow_suppress) {
        chk_suppress_ = new QCheckBox("Больше не предлагать при запуске");
        chk_suppress_->setFocusPolicy(Qt::NoFocus);
        bottom->addWidget(chk_suppress_);
    }
    bottom->addStretch();

    btn_rescan_ = new QPushButton("Проверить снова");
    btn_rescan_->setFocusPolicy(Qt::NoFocus);
    btn_activate_ = new QPushButton("Включить CUDA");
    btn_activate_->setObjectName("primary");
    btn_activate_->setFocusPolicy(Qt::NoFocus);
    auto* btn_close = new QPushButton("Закрыть");
    btn_close->setFocusPolicy(Qt::NoFocus);

    bottom->addWidget(btn_rescan_);
    bottom->addWidget(btn_activate_);
    bottom->addWidget(btn_close);
    root->addLayout(bottom);

    connect(btn_dl_ort_, &QPushButton::clicked, this, &CudaSetupDialog::start_provider_download);
    connect(btn_cancel_dl_, &QPushButton::clicked, this, [this] {
        if (sync_) sync_->cancel_cuda_download();
    });
    connect(btn_dl_cuda_, &QPushButton::clicked, this, [] {
        QDesktopServices::openUrl(QUrl(QString::fromLatin1(kCuda12DownloadUrl)));
    });
    connect(btn_dl_cudnn_, &QPushButton::clicked, this, [] {
        QDesktopServices::openUrl(QUrl(QString::fromLatin1(kCudnn9DownloadUrl)));
    });
    connect(btn_pick_dir_, &QPushButton::clicked, this, [this] {
        const QString dir = QFileDialog::getExistingDirectory(
            this, "Выберите папку с библиотеками CUDA 12 / cuDNN 9 / venv");
        if (!dir.isEmpty()) {
            emit custom_dir_selected(dir);
            refresh(true);
        }
    });
    connect(btn_rescan_, &QPushButton::clicked, this, [this] { refresh(true); });
    connect(btn_activate_, &QPushButton::clicked, this, [this] {
        emit activate_cuda_requested();
        accept();
    });
    connect(btn_close, &QPushButton::clicked, this, &QDialog::reject);

    if (sync_) {
        connect(sync_, &NetSync::cuda_progress, this,
                [this](qint64 got, qint64 total, const QString& text) {
                    progress_lbl_->setVisible(true);
                    progress_lbl_->setText(text);
                    progress_bar_->setVisible(true);
                    if (total > 0) {
                        progress_bar_->setRange(0, 1000);
                        progress_bar_->setValue(
                            static_cast<int>(std::min<qint64>(1000, (got * 1000) / total)));
                    } else {
                        progress_bar_->setRange(0, 0);
                    }
                });
        connect(sync_, &NetSync::cuda_provider_ready, this, [this](const QString& dir) {
            btn_dl_ort_->setEnabled(true);
            btn_cancel_dl_->setVisible(false);
            progress_bar_->setRange(0, 100);
            progress_bar_->setValue(100);
            progress_lbl_->setText("ORT CUDA-провайдер установлен в " + dir);
            refresh(true);
        });
        connect(sync_, &NetSync::cuda_failed, this, [this](const QString& err) {
            btn_dl_ort_->setEnabled(true);
            btn_cancel_dl_->setVisible(false);
            progress_bar_->setVisible(false);
            progress_lbl_->setVisible(true);
            progress_lbl_->setText(err);
        });
    }

    refresh(false);
}

CudaSetupDialog::~CudaSetupDialog() = default;

bool CudaSetupDialog::suppress_future_prompts() const {
    return chk_suppress_ && chk_suppress_->isChecked();
}

void CudaSetupDialog::closeEvent(QCloseEvent* ev) {
    if (sync_ && sync_->cuda_download_active()) {
        sync_->cancel_cuda_download();
    }
    QDialog::closeEvent(ev);
}

void CudaSetupDialog::refresh(bool force_refresh) {
    if (!probe_fn_) return;
    apply_diagnostics(probe_fn_(force_refresh));
}

void CudaSetupDialog::apply_diagnostics(const CudaDiagnostics& diag) {
    last_diag_ = diag;

    if (diag.ready()) {
        banner_->setStyleSheet(
            "QFrame { background: #1f3626; border: 1px solid #3fb35f; border-radius: 5px; }"
            "QLabel { border: none; background: transparent; color: #dcf5e3; }");
        const QString gpu_txt = diag.gpu_name.empty()
                                    ? QStringLiteral("Видеокарта NVIDIA")
                                    : QString::fromStdString(diag.gpu_name);
        banner_lbl_->setText(
            QString("<b>CUDA готова к работе!</b> %1 — все необходимые библиотеки найдены. "
                    "Нажмите «Включить CUDA», чтобы ускорить анализ и игру.")
                .arg(gpu_txt.toHtmlEscaped()));
    } else if (diag.has_nvidia_gpu) {
        banner_->setStyleSheet(
            "QFrame { background: #382e1e; border: 1px solid #e0932b; border-radius: 5px; }"
            "QLabel { border: none; background: transparent; color: #f6e7cf; }");
        const QString gpu_txt = diag.gpu_name.empty()
                                    ? QStringLiteral("NVIDIA")
                                    : QString::fromStdString(diag.gpu_name);
        banner_lbl_->setText(
            QString("<b>Обнаружена видеокарта %1</b>, но сейчас анализ идёт без CUDA. "
                    "Установите недостающие компоненты ниже — анализ станет быстрее в 10–30 раз.")
                .arg(gpu_txt.toHtmlEscaped()));
    } else {
        banner_->setStyleSheet(
            QString("QFrame { background: %1; border: 1px solid %2; border-radius: 5px; }"
                    "QLabel { border: none; background: transparent; color: %3; }")
                .arg(theme::BG2, theme::BORDER, theme::FG));
        banner_lbl_->setText(
            "<b>Видеокарта или драйвер NVIDIA не найдены.</b> Если на ПК есть видеокарта NVIDIA, "
            "установите актуальный драйвер NVIDIA и CUDA 12, затем нажмите «Проверить снова».");
    }

    // Row 1: GPU / driver
    if (diag.has_nvidia_driver) {
        QString info = diag.gpu_name.empty() ? QStringLiteral("Драйвер NVIDIA найден")
                                             : QString::fromStdString(diag.gpu_name);
        if (!diag.driver_version.empty()) {
            info += QString(" (драйвер %1)").arg(QString::fromStdString(diag.driver_version));
        }
        row_gpu_->setText(status_html(true, info));
    } else {
        row_gpu_->setText(status_html(false, "Драйвер NVIDIA не обнаружен (libcuda / nvcuda)"));
    }

    // Row 2: CUDA 12
    if (diag.has_cuda12_runtime) {
        const QString where = diag.cuda12_dir.empty()
                                  ? QStringLiteral("системные библиотеки")
                                  : compact_path(diag.cuda12_dir);
        row_cuda12_->setText(status_html(true, "Найдена (" + where + ")"));
    } else {
        QStringList missing;
        for (const auto& m : diag.missing_cuda12_libs) missing.push_back(QString::fromStdString(m));
        QString msg = "Не найдены: " + missing.join(", ");
        if (diag.has_cuda13_only) {
            msg = "Найдена только CUDA 13, а ONNX Runtime 1.24.4 требует CUDA 12.x (" + msg + ")";
        }
        row_cuda12_->setText(status_html(false, msg));
    }

    // Row 3: cuDNN 9
    if (diag.has_cudnn9) {
        row_cudnn9_->setText(status_html(true, "Найдена (" + compact_path(diag.cudnn9_path) + ")"));
    } else {
        row_cudnn9_->setText(status_html(false, "Не найдена (нужна cuDNN 9.x для CUDA 12)"));
    }

    // Row 4: ORT CUDA provider
    if (diag.has_ort_cuda_provider) {
        row_ort_->setText(
            status_html(true, "Найден (" + compact_path(diag.ort_cuda_path) + ")"));
    } else {
        row_ort_->setText(
            status_html(false, "Не найден — нажмите кнопку ниже для автоматической загрузки"));
    }

    const bool downloading = sync_ && sync_->cuda_download_active();
    btn_dl_ort_->setEnabled(!downloading && !diag.has_ort_cuda_provider);
    btn_dl_ort_->setText(diag.has_ort_cuda_provider
                             ? "✓ ORT CUDA-провайдер уже установлен"
                             : "⬇ Скачать ORT CUDA-провайдер (1.24.4)");
    btn_cancel_dl_->setVisible(downloading);
    btn_activate_->setEnabled(diag.ready() && !downloading);
}

void CudaSetupDialog::start_provider_download() {
    if (!sync_ || sync_->cuda_download_active()) return;
    btn_dl_ort_->setEnabled(false);
    btn_cancel_dl_->setVisible(true);
    progress_lbl_->setVisible(true);
    progress_bar_->setVisible(true);
    progress_bar_->setRange(0, 0);
    sync_->fetch_cuda_provider(provider_install_dir_);
}
