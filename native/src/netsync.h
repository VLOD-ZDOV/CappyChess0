// Downloads the newest published network from the project's GitHub releases.
//
// The GUI ships without weights: the release assets are the single source of
// truth, so a user always gets the same .onnx the published engine uses.

#pragma once

#include <QObject>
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

    // A net placed next to the executable wins over the downloaded one.
    static QString bundled_net();

signals:
    void status(const QString& text);
    void ready(const QString& path);
    void app_ready(const QString& archive_path);
    void failed(const QString& text);

private:
    enum class Mode { Net, App };

    void on_release_json(QNetworkReply* reply);
    void download_asset(const QString& url, const QString& file_name, const QString& dest_dir);
    void finish_download(const QString& path);
    static QString nets_dir();

    QNetworkAccessManager* nam_ = nullptr;
    Mode mode_ = Mode::Net;
    QString sums_;
    QString pending_name_;
};
