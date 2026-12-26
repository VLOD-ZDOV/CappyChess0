// Downloads the newest published network, app updates, and the ONNX Runtime
// CUDA execution provider package.

#pragma once

#include <QObject>
#include <QPointer>
#include <QString>

class QNetworkAccessManager;
class QNetworkReply;

class NetSync : public QObject {
    Q_OBJECT
public:
    explicit NetSync(QObject* parent = nullptr);

    // Latest .onnx among the release assets; downloads it once and caches it.
    void fetch_latest();

    // Latest desktop GUI archive from the release assets; downloads and verifies SHA256.
    void fetch_app_update();

    // Official ONNX Runtime 1.24.4 CUDA execution provider from NuGet;
    // extracts the provider shared library into `target_dir`.
    void fetch_cuda_provider(const QString& target_dir);
    void cancel_cuda_download();
    bool cuda_download_active() const { return cuda_reply_ != nullptr; }

    // A net placed next to the executable wins over the downloaded one.
    static QString bundled_net();

    // Local writable cache directory for downloaded CUDA libraries.
    static QString cuda_cache_dir();

signals:
    void status(const QString& text);
    void ready(const QString& path);
    void app_ready(const QString& archive_path);
    void failed(const QString& text);

    void cuda_progress(qint64 got, qint64 total, const QString& text);
    void cuda_provider_ready(const QString& install_dir);
    void cuda_failed(const QString& text);

private:
    enum class Mode { Net, App };

    void on_release_json(QNetworkReply* reply);
    void download_asset(const QString& url, const QString& file_name, const QString& dest_dir);
    void finish_download(const QString& path);
    void extract_cuda_nupkg(const QString& nupkg_path, const QString& target_dir);
    static QString nets_dir();

    QNetworkAccessManager* nam_ = nullptr;
    Mode mode_ = Mode::Net;
    QString sums_;
    QString pending_name_;
    QPointer<QNetworkReply> cuda_reply_;
};
