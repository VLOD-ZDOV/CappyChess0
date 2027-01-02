#include "netsync.h"

#include <QCoreApplication>
#include <QCryptographicHash>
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
#include <QProcess>
#include <QRegularExpression>
#include <QStandardPaths>
#include <QUrl>

namespace {
constexpr const char* kApiLatest =
    "https://api.github.com/repos/VLOD-ZDOV/CappyChess0/releases/latest";
constexpr const char* kReleasesPage = "https://github.com/VLOD-ZDOV/CappyChess0/releases";

#ifdef Q_OS_WIN
constexpr const char* kOrtCudaNugetUrl =
    "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.windows/1.24.4/"
    "microsoft.ml.onnxruntime.gpu.windows.1.24.4.nupkg";
#else
constexpr const char* kOrtCudaNugetUrl =
    "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.linux/1.24.4/"
    "microsoft.ml.onnxruntime.gpu.linux.1.24.4.nupkg";
#endif

constexpr const char* kFsfReleaseBase =
    "https://github.com/fairy-stockfish/Fairy-Stockfish/releases/download/fairy_sf_14/";
constexpr const char* kFsfNnueFile = "capablanca-bb644ef32758.nnue";
constexpr const char* kFsfNnueUrl =
    "https://drive.usercontent.google.com/download?"
    "id=1FbTMVSE8MA_0hrTTcTm5edYXTH8PItHR&export=download&confirm=t";

bool cpu_supports_bmi2() {
#ifdef Q_OS_LINUX
    QFile f("/proc/cpuinfo");
    if (f.open(QIODevice::ReadOnly)) {
        const QByteArray txt = f.readAll();
        return txt.contains(" bmi2");
    }
#endif
    return false;
}

QNetworkRequest api_request(const QUrl& url) {
    QNetworkRequest req(url);
    req.setHeader(QNetworkRequest::UserAgentHeader, "CapablancaGUI/1.0");
    req.setRawHeader("Accept", "application/vnd.github+json");
    req.setAttribute(QNetworkRequest::RedirectPolicyAttribute,
                     QNetworkRequest::NoLessSafeRedirectPolicy);
    return req;
}

QNetworkRequest plain_request(const QUrl& url) {
    QNetworkRequest req(url);
    req.setHeader(QNetworkRequest::UserAgentHeader, "CapablancaGUI/1.0");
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

QString NetSync::cuda_cache_dir() {
    QString base = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
    if (base.isEmpty()) base = QDir::homePath() + "/.capablanca";
    return base + "/cuda/lib";
}

QString NetSync::fsf_cache_dir() {
    QString base = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
    if (base.isEmpty()) base = QDir::homePath() + "/.capablanca";
    return base + "/fsf";
}

void NetSync::cancel_fsf_download() {
    if (fsf_reply_) fsf_reply_->abort();
}

bool NetSync::fsf_download_active() const {
    return !fsf_reply_.isNull();
}

void NetSync::fetch_fsf_binary() {
    if (fsf_reply_) return;
    const QString dir = fsf_cache_dir();
    QDir().mkpath(dir);

#ifdef Q_OS_WIN
    const QString name = QStringLiteral("fairy-stockfish-largeboard_x86-64-modern.exe");
#else
    const QString name = cpu_supports_bmi2()
                             ? QStringLiteral("fairy-stockfish-largeboard_x86-64-bmi2")
                             : QStringLiteral("fairy-stockfish-largeboard_x86-64-modern");
#endif
    const QString target = dir + "/" + name;
    if (QFileInfo::exists(target) && QFileInfo(target).size() > 500 * 1024) {
#ifndef Q_OS_WIN
        QFile::setPermissions(target, QFile::permissions(target) | QFileDevice::ExeOwner |
                                          QFileDevice::ExeGroup | QFileDevice::ExeOther);
#endif
        emit status("Fairy-Stockfish уже скачан: " + name);
        emit fsf_binary_ready(target);
        return;
    }

    const QString partial = target + ".part";
    auto* file = new QFile(partial);
    if (!file->open(QIODevice::WriteOnly)) {
        delete file;
        emit fsf_failed("Не удалось открыть файл для записи: " + partial);
        return;
    }

    const QUrl url(QString::fromLatin1(kFsfReleaseBase) + name);
    emit fsf_progress(0, 0, "Скачиваю Fairy-Stockfish 14 LB…");
    emit status("Скачиваю " + name + "…");

    QNetworkReply* reply = nam_->get(plain_request(url));
    fsf_reply_ = reply;

    connect(reply, &QNetworkReply::readyRead, this, [reply, file] { file->write(reply->readAll()); });
    connect(reply, &QNetworkReply::downloadProgress, this, [this, name](qint64 got, qint64 total) {
        const QString msg =
            total > 0 ? QString("Скачиваю %1: %2 / %3 МБ")
                            .arg(name)
                            .arg(got / 1048576.0, 0, 'f', 1)
                            .arg(total / 1048576.0, 0, 'f', 1)
                      : QString("Скачиваю %1: %2 МБ").arg(name).arg(got / 1048576.0, 0, 'f', 1);
        emit fsf_progress(got, total, msg);
        emit status(msg);
    });
    connect(reply, &QNetworkReply::finished, this, [this, reply, file, target, partial, name] {
        file->write(reply->readAll());
        file->close();
        const auto err_code = reply->error();
        const QString err_str = reply->errorString();
        if (fsf_reply_ == reply) fsf_reply_.clear();
        reply->deleteLater();
        delete file;

        if (err_code != QNetworkReply::NoError) {
            QFile::remove(partial);
            emit fsf_failed(err_code == QNetworkReply::OperationCanceledError
                                ? QStringLiteral("Загрузка Fairy-Stockfish отменена.")
                                : QString("Не удалось скачать Fairy-Stockfish: %1").arg(err_str));
            return;
        }
        if (QFileInfo(partial).size() < 500 * 1024) {
            QFile::remove(partial);
            emit fsf_failed("Скачанный файл Fairy-Stockfish слишком мал или повреждён.");
            return;
        }
        QFile::remove(target);
        if (!QFile::rename(partial, target)) {
            QFile::remove(partial);
            emit fsf_failed("Не удалось сохранить " + target);
            return;
        }
#ifndef Q_OS_WIN
        QFile::setPermissions(target, QFile::permissions(target) | QFileDevice::ExeOwner |
                                          QFileDevice::ExeGroup | QFileDevice::ExeOther);
#endif
        emit status("Fairy-Stockfish готов: " + name);
        emit fsf_binary_ready(target);
    });
}

void NetSync::fetch_fsf_nnue() {
    if (fsf_reply_) return;
    const QString dir = fsf_cache_dir();
    QDir().mkpath(dir);

    const QString name = QString::fromLatin1(kFsfNnueFile);
    const QString target = dir + "/" + name;
    if (QFileInfo::exists(target) && QFileInfo(target).size() > 50 * 1024 * 1024) {
        emit status("NNUE уже скачана: " + name);
        emit fsf_nnue_ready(target);
        return;
    }

    const QString partial = target + ".part";
    auto* file = new QFile(partial);
    if (!file->open(QIODevice::WriteOnly)) {
        delete file;
        emit fsf_failed("Не удалось открыть файл для записи: " + partial);
        return;
    }

    emit fsf_progress(0, 0, "Скачиваю NNUE (capablanca-bb644ef32758.nnue, ~97 МБ)…");
    emit status("Скачиваю NNUE для Fairy-Stockfish…");

    QNetworkReply* reply = nam_->get(plain_request(QUrl(kFsfNnueUrl)));
    fsf_reply_ = reply;

    connect(reply, &QNetworkReply::readyRead, this, [reply, file] { file->write(reply->readAll()); });
    connect(reply, &QNetworkReply::downloadProgress, this, [this](qint64 got, qint64 total) {
        const QString msg =
            total > 0 ? QString("Скачиваю NNUE: %1 / %2 МБ")
                            .arg(got / 1048576.0, 0, 'f', 1)
                            .arg(total / 1048576.0, 0, 'f', 1)
                      : QString("Скачиваю NNUE: %1 МБ").arg(got / 1048576.0, 0, 'f', 1);
        emit fsf_progress(got, total, msg);
        emit status(msg);
    });
    connect(reply, &QNetworkReply::finished, this, [this, reply, file, target, partial, name] {
        file->write(reply->readAll());
        file->close();
        const auto err_code = reply->error();
        const QString err_str = reply->errorString();
        if (fsf_reply_ == reply) fsf_reply_.clear();
        reply->deleteLater();
        delete file;

        if (err_code != QNetworkReply::NoError) {
            QFile::remove(partial);
            emit fsf_failed(err_code == QNetworkReply::OperationCanceledError
                                ? QStringLiteral("Загрузка NNUE отменена.")
                                : QString("Не удалось скачать NNUE: %1").arg(err_str));
            return;
        }
        // Guard against small HTML error/interstitial pages.
        bool valid = QFileInfo(partial).size() > 50 * 1024 * 1024;
        if (valid) {
            QFile check(partial);
            if (check.open(QIODevice::ReadOnly)) {
                const QByteArray head = check.read(32).trimmed().toLower();
                if (head.startsWith("<!doc") || head.startsWith("<html")) valid = false;
            }
        }
        if (!valid) {
            QFile::remove(partial);
            emit fsf_failed(
                "Не удалось получить корректный файл NNUE (возможно, Google Drive вернул страницу "
                "подтверждения). Скачайте вручную с fairy-stockfish.github.io/nnue/");
            return;
        }
        QFile::remove(target);
        if (!QFile::rename(partial, target)) {
            QFile::remove(partial);
            emit fsf_failed("Не удалось сохранить " + target);
            return;
        }
        emit status("NNUE готова: " + name);
        emit fsf_nnue_ready(target);
    });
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

void NetSync::cancel_cuda_download() {
    if (cuda_reply_) {
        cuda_reply_->abort();
    }
}

bool NetSync::cuda_download_active() const {
    return !cuda_reply_.isNull();
}

void NetSync::fetch_cuda_provider(const QString& target_dir) {
    if (cuda_reply_) return;
    QDir().mkpath(target_dir);
    QString tmp_dir = QStandardPaths::writableLocation(QStandardPaths::TempLocation);
    if (tmp_dir.isEmpty()) tmp_dir = QDir::tempPath();
    QDir().mkpath(tmp_dir);

    const QString nupkg = tmp_dir + "/ort-cuda-1.24.4.nupkg";
    const QString partial = nupkg + ".part";
    auto* file = new QFile(partial);
    if (!file->open(QIODevice::WriteOnly)) {
        delete file;
        emit cuda_failed("Не удалось открыть временный файл для записи: " + partial);
        return;
    }

    emit cuda_progress(0, 0, "Подключаюсь к NuGet (ONNX Runtime CUDA 1.24.4)…");
    emit status("Скачиваю ONNX Runtime CUDA-провайдер…");

    QNetworkReply* reply = nam_->get(plain_request(QUrl(kOrtCudaNugetUrl)));
    cuda_reply_ = reply;

    connect(reply, &QNetworkReply::readyRead, this, [reply, file] { file->write(reply->readAll()); });
    connect(reply, &QNetworkReply::downloadProgress, this, [this](qint64 got, qint64 total) {
        if (total > 0) {
            const QString msg = QString("Скачиваю ORT CUDA-провайдер: %1 / %2 МБ")
                                    .arg(got / 1048576.0, 0, 'f', 1)
                                    .arg(total / 1048576.0, 0, 'f', 1);
            emit cuda_progress(got, total, msg);
            emit status(msg);
        } else {
            const QString msg =
                QString("Скачиваю ORT CUDA-провайдер: %1 МБ").arg(got / 1048576.0, 0, 'f', 1);
            emit cuda_progress(got, 0, msg);
        }
    });
    connect(reply, &QNetworkReply::finished, this, [this, reply, file, nupkg, partial, target_dir] {
        file->write(reply->readAll());
        file->close();
        const auto err_code = reply->error();
        const QString err_str = reply->errorString();
        if (cuda_reply_ == reply) cuda_reply_.clear();
        reply->deleteLater();
        delete file;

        if (err_code != QNetworkReply::NoError) {
            QFile::remove(partial);
            if (err_code == QNetworkReply::OperationCanceledError) {
                emit cuda_failed("Загрузка отменена.");
            } else {
                emit cuda_failed("Не удалось скачать ORT CUDA-провайдер: " + err_str);
            }
            return;
        }
        QFile::remove(nupkg);
        if (!QFile::rename(partial, nupkg)) {
            QFile::remove(partial);
            emit cuda_failed("Не удалось сохранить пакет " + nupkg);
            return;
        }
        extract_cuda_nupkg(nupkg, target_dir);
    });
}

void NetSync::extract_cuda_nupkg(const QString& nupkg_path, const QString& target_dir) {
    emit cuda_progress(0, 0, "Распаковываю библиотеку CUDA-провайдера…");
    emit status("Распаковываю ORT CUDA-провайдер…");

    auto* proc = new QProcess(this);
    proc->setProcessChannelMode(QProcess::MergedChannels);

#ifdef Q_OS_WIN
    const QString ps_script =
        "Add-Type -AssemblyName System.IO.Compression.FileSystem; "
        "$z = [System.IO.Compression.ZipFile]::OpenRead($args[0]); "
        "$dst = $args[1]; "
        "New-Item -ItemType Directory -Force -Path $dst | Out-Null; "
        "$wanted = @('onnxruntime_providers_cuda.dll','onnxruntime_providers_shared.dll'); "
        "foreach ($e in $z.Entries) { "
        "  if ($e.FullName -like 'runtimes/win-x64/native/*' -and ($wanted -contains $e.Name)) { "
        "    [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, (Join-Path $dst $e.Name), $true); "
        "  } "
        "}; "
        "$z.Dispose()";
    proc->setProgram("powershell.exe");
    proc->setArguments({"-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script,
                        nupkg_path, target_dir});
#else
    const QString sh_script =
        "set -e; "
        "if command -v unzip >/dev/null 2>&1; then "
        "  unzip -o -j \"$1\" "
        "    'runtimes/linux-x64/native/libonnxruntime_providers_cuda.so' "
        "    'runtimes/linux-x64/native/libonnxruntime_providers_shared.so' "
        "    -d \"$2\"; "
        "elif command -v python3 >/dev/null 2>&1; then "
        "  python3 -c 'import os, shutil, sys, zipfile; "
        "z=zipfile.ZipFile(sys.argv[1]); dst=sys.argv[2]; "
        "os.makedirs(dst, exist_ok=True); "
        "names=(\"runtimes/linux-x64/native/libonnxruntime_providers_cuda.so\","
        "\"runtimes/linux-x64/native/libonnxruntime_providers_shared.so\"); "
        "[shutil.copyfileobj(z.open(n), open(os.path.join(dst, os.path.basename(n)), \"wb\")) "
        "for n in names if n in z.namelist()]' \"$1\" \"$2\"; "
        "else "
        "  echo 'Не найдены unzip или python3 для распаковки .nupkg' >&2; exit 2; "
        "fi";
    proc->setProgram("/bin/sh");
    proc->setArguments({"-c", sh_script, "cb-cuda-extract", nupkg_path, target_dir});
#endif

    connect(proc, &QProcess::finished, this,
            [this, proc, nupkg_path, target_dir](int code, QProcess::ExitStatus st) {
                const QString out = QString::fromLocal8Bit(proc->readAll()).trimmed();
                proc->deleteLater();
                QFile::remove(nupkg_path);

#ifdef Q_OS_WIN
                const QString expected = target_dir + "/onnxruntime_providers_cuda.dll";
#else
                const QString expected = target_dir + "/libonnxruntime_providers_cuda.so";
#endif
                if (st != QProcess::NormalExit || code != 0 || !QFileInfo::exists(expected)) {
                    emit cuda_failed(
                        QString("Не удалось распаковать ORT CUDA-провайдер.\n%1")
                            .arg(out.isEmpty() ? QString("Код выхода: %1").arg(code) : out));
                    return;
                }
                emit status("ORT CUDA-провайдер установлен: " + target_dir);
                emit cuda_provider_ready(target_dir);
            });
    connect(proc, &QProcess::errorOccurred, this, [this, proc, nupkg_path](QProcess::ProcessError) {
        const QString err = proc->errorString();
        proc->deleteLater();
        QFile::remove(nupkg_path);
        emit cuda_failed("Не удалось запустить распаковку: " + err);
    });
    proc->start();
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
