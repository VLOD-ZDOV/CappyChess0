#include "netsync.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkAccessManager>
#include <QNetworkProxy>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QRegularExpression>
#include <QStandardPaths>
#include <QUrl>

namespace {
constexpr const char* kApiLatest =
    "https://api.github.com/repos/VLOD-ZDOV/CappyChess0/releases/latest";
constexpr const char* kReleasesPage = "https://github.com/VLOD-ZDOV/CappyChess0/releases";

QNetworkRequest api_request(const QUrl& url) {
    QNetworkRequest req(url);
    req.setHeader(QNetworkRequest::UserAgentHeader, "CapablancaGUI/1.0");
    req.setRawHeader("Accept", "application/vnd.github+json");
    req.setAttribute(QNetworkRequest::RedirectPolicyAttribute,
                     QNetworkRequest::NoLessSafeRedirectPolicy);
    return req;
}
}  // namespace

NetSync::NetSync(QObject* parent) : QObject(parent), nam_(new QNetworkAccessManager(this)) {
    // Qt otherwise picks up the system proxy, which on desktops with a local
    // filtering daemon can point at a port that refuses. The releases are public
    // and plain HTTPS, so going direct is both simpler and more predictable.
    nam_->setProxy(QNetworkProxy(QNetworkProxy::NoProxy));
}

QString NetSync::nets_dir() {
    QString base = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
    if (base.isEmpty()) base = QDir::homePath() + "/.capablanca";
    return base + "/nets";
}

QString NetSync::bundled_net() {
    const QString dir = QCoreApplication::applicationDirPath();
    const QStringList candidates = {"capablanca.onnx", "net.onnx"};
    for (const QString& name : candidates) {
        const QString path = dir + "/" + name;
        if (QFileInfo::exists(path)) return path;
    }
    return {};
}

void NetSync::fetch_latest() {
    mode_ = Mode::Net;
    emit status("Запрашиваю список релизов…");
    QNetworkReply* reply = nam_->get(api_request(QUrl(kApiLatest)));
    connect(reply, &QNetworkReply::finished, this, [this, reply] { on_release_json(reply); });
}

void NetSync::fetch_app_update() {
    mode_ = Mode::App;
    emit status("Проверяю обновление приложения…");
    QNetworkReply* reply = nam_->get(api_request(QUrl(kApiLatest)));
    connect(reply, &QNetworkReply::finished, this, [this, reply] { on_release_json(reply); });
}

void NetSync::on_release_json(QNetworkReply* reply) {
    reply->deleteLater();
    if (reply->error() != QNetworkReply::NoError) {
        emit failed(QString("Не удалось получить релизы: %1 (код %2)")
                        .arg(reply->errorString())
                        .arg(int(reply->error())));
        return;
    }
    const QByteArray body = reply->readAll();
    const QJsonDocument doc = QJsonDocument::fromJson(body);
    if (!doc.isObject()) {
        emit failed("Ответ GitHub не разобрался как JSON");
        return;
    }
    const QJsonObject obj = doc.object();
    const QString tag = obj.value("tag_name").toString();
    QString asset_url, asset_name, sums_url;
    for (const QJsonValue& v : obj.value("assets").toArray()) {
        const QJsonObject a = v.toObject();
        const QString name = a.value("name").toString();
        const QString url = a.value("browser_download_url").toString();
        if (mode_ == Mode::Net) {
            if (name.endsWith(".onnx", Qt::CaseInsensitive) && asset_url.isEmpty()) {
                asset_url = url;
                asset_name = name;
            }
        } else {
#ifdef Q_OS_WIN
            const bool is_gui = name.startsWith("capablanca-gui-", Qt::CaseInsensitive) &&
                                name.endsWith(".zip", Qt::CaseInsensitive);
#else
            const bool is_gui = name.startsWith("capablanca-gui-", Qt::CaseInsensitive) &&
                                name.endsWith("-linux-x64.tar.zst", Qt::CaseInsensitive);
#endif
            if (is_gui && asset_url.isEmpty()) {
                asset_url = url;
                asset_name = name;
            }
        }
        if (name.startsWith("SHA256SUMS", Qt::CaseInsensitive)) sums_url = url;
    }
    if (asset_url.isEmpty()) {
        emit failed(QString("В релизе %1 нет нужного файла. Откройте вручную: %2")
                        .arg(tag, kReleasesPage));
        return;
    }

    QString dest_dir;
    if (mode_ == Mode::Net) {
        dest_dir = nets_dir();
        QDir().mkpath(dest_dir);
        const QString target = dest_dir + "/" + asset_name;
        if (QFileInfo::exists(target) && QFileInfo(target).size() > 1024 * 1024) {
            emit status(QString("Сеть релиза %1 уже скачана").arg(tag));
            emit ready(target);
            return;
        }
    } else {
        dest_dir = QStandardPaths::writableLocation(QStandardPaths::TempLocation);
        if (dest_dir.isEmpty()) dest_dir = QDir::tempPath();
        QDir().mkpath(dest_dir);
    }

    pending_name_ = asset_name;
    sums_.clear();
    if (!sums_url.isEmpty()) {
        emit status("Скачиваю контрольные суммы…");
        QNetworkReply* sums = nam_->get(api_request(QUrl(sums_url)));
        connect(sums, &QNetworkReply::finished, this, [this, sums, asset_url, dest_dir] {
            if (sums->error() == QNetworkReply::NoError) sums_ = QString::fromUtf8(sums->readAll());
            sums->deleteLater();
            download_asset(asset_url, pending_name_, dest_dir);
        });
    } else {
        download_asset(asset_url, pending_name_, dest_dir);
    }
}

void NetSync::download_asset(const QString& url, const QString& file_name, const QString& dest_dir) {
    emit status(QString("Скачиваю %1…").arg(file_name));
    QNetworkReply* reply = nam_->get(api_request(QUrl(url)));
    const QString target = dest_dir + "/" + file_name;
    const QString partial = target + ".part";
    auto* file = new QFile(partial);
    if (!file->open(QIODevice::WriteOnly)) {
        delete file;
        emit failed("Не удалось открыть файл для записи: " + partial);
        return;
    }
    connect(reply, &QNetworkReply::readyRead, this, [reply, file] { file->write(reply->readAll()); });
    connect(reply, &QNetworkReply::downloadProgress, this, [this, file_name](qint64 got, qint64 total) {
        if (total > 0)
            emit status(QString("Скачиваю %1: %2 / %3 МБ")
                            .arg(file_name)
                            .arg(got / 1048576.0, 0, 'f', 0)
                            .arg(total / 1048576.0, 0, 'f', 0));
    });
    connect(reply, &QNetworkReply::finished, this, [this, reply, file, target, partial] {
        file->write(reply->readAll());
        file->close();
        const bool ok = reply->error() == QNetworkReply::NoError;
        const QString err = reply->errorString();
        reply->deleteLater();
        delete file;
        if (!ok) {
            QFile::remove(partial);
            emit failed("Скачивание прервалось: " + err);
            return;
        }
        QFile::remove(target);
        if (!QFile::rename(partial, target)) {
            emit failed("Не удалось переименовать " + partial);
            return;
        }
        finish_download(target);
    });
}

void NetSync::finish_download(const QString& path) {
    if (!sums_.isEmpty()) {
        // "<sha256>  <name>" lines; verify when the release publishes sums.
        const QString name = QFileInfo(path).fileName();
        static const QRegularExpression re("([0-9a-fA-F]{64})\\s+\\*?(\\S+)");
        auto it = re.globalMatch(sums_);
        QString want;
        while (it.hasNext()) {
            const auto m = it.next();
            if (m.captured(2) == name) want = m.captured(1).toLower();
        }
        if (!want.isEmpty()) {
            QFile f(path);
            if (f.open(QIODevice::ReadOnly)) {
                QCryptographicHash h(QCryptographicHash::Sha256);
                h.addData(&f);
                const QString got = QString::fromLatin1(h.result().toHex());
                if (got != want) {
                    f.close();
                    QFile::remove(path);
                    emit failed("Контрольная сумма не совпала, файл удалён");
                    return;
                }
            }
        }
    }
    if (mode_ == Mode::Net) {
        emit status("Сеть готова: " + QFileInfo(path).fileName());
        emit ready(path);
    } else {
        emit status("Обновление скачано: " + QFileInfo(path).fileName());
        emit app_ready(path);
    }
}
