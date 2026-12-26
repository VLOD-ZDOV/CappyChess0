// Interactive CUDA discovery, diagnostics, and download/setup dialog.

#pragma once

#include <QDialog>
#include <QString>

#include <functional>

#include "net.h"

class NetSync;
class QCheckBox;
class QFrame;
class QLabel;
class QProgressBar;
class QPushButton;

class CudaSetupDialog : public QDialog {
    Q_OBJECT
public:
    using ProbeFn = std::function<CudaDiagnostics(bool force_refresh)>;

    CudaSetupDialog(NetSync* sync,
                    ProbeFn probe_fn,
                    QString provider_install_dir,
                    bool allow_suppress,
                    QWidget* parent = nullptr);
    ~CudaSetupDialog() override;

    bool suppress_future_prompts() const;

signals:
    void custom_dir_selected(const QString& dir);
    void activate_cuda_requested();

protected:
    void closeEvent(QCloseEvent* ev) override;

private:
    void refresh(bool force_refresh);
    void apply_diagnostics(const CudaDiagnostics& diag);
    void start_provider_download();

    NetSync* sync_ = nullptr;
    ProbeFn probe_fn_;
    QString provider_install_dir_;
    CudaDiagnostics last_diag_;

    QFrame* banner_ = nullptr;
    QLabel* banner_lbl_ = nullptr;
    QLabel* row_gpu_ = nullptr;
    QLabel* row_cuda12_ = nullptr;
    QLabel* row_cudnn9_ = nullptr;
    QLabel* row_ort_ = nullptr;
    QLabel* progress_lbl_ = nullptr;
    QProgressBar* progress_bar_ = nullptr;
    QPushButton* btn_dl_ort_ = nullptr;
    QPushButton* btn_cancel_dl_ = nullptr;
    QPushButton* btn_dl_cuda_ = nullptr;
    QPushButton* btn_dl_cudnn_ = nullptr;
    QPushButton* btn_pick_dir_ = nullptr;
    QPushButton* btn_rescan_ = nullptr;
    QPushButton* btn_activate_ = nullptr;
    QCheckBox* chk_suppress_ = nullptr;
};
