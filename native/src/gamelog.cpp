#include "gamelog.h"

#include <QDateTime>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QDir>
#include <QFile>
#include <QSaveFile>
#include <QStandardPaths>

#include <cmath>

#include "engine.h"

namespace {
QString result_word(double r) {
    if (r > 0.5) return "победа белых";
    if (r < -0.5) return "победа чёрных";
    return "ничья";
}
}  // namespace

void GameLog::reset() {
    active_ = false;
    plies_.clear();
    result_ = 0.0;
    finished_ = false;
}

void GameLog::start(const QString& mode, const QString& net_name) {
    reset();
    dir_ = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + "/games";
    QDir().mkpath(dir_);
    started_ = QDateTime::currentDateTime().toString("yyyy-MM-dd HH:mm:ss");
    base_ = dir_ + "/game_" + QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
    mode_ = mode;
    net_ = net_name;
    active_ = true;
    flush();
}

void GameLog::set_move(int ply, uint32_t move, double eval_white) {
    if (!active_ || ply < 0) return;
    if (plies_.size() > ply + 1) plies_.resize(ply + 1);
    while (plies_.size() <= ply) plies_.append(Ply{});
    plies_[ply].move = move;
    plies_[ply].eval = eval_white;
    flush();
}

void GameLog::finish(double result_white) {
    if (!active_) return;
    result_ = result_white;
    finished_ = true;
    flush();
    active_ = false;
}

void GameLog::flush() {
    if (base_.isEmpty()) return;

    QString side = mode_ == "play_white" ? "белые" : mode_ == "play_black" ? "чёрные" : "—";
    QString text = QString("Capablanca — %1\nсеть: %2   ты: %3   результат: %4\n\n")
                       .arg(started_, net_, side,
                            finished_ ? result_word(result_) : "не окончена");
    QString line;
    for (int i = 0; i < plies_.size(); ++i) {
        const QString mv = QString::fromStdString(move_uci(plies_[i].move));
        if (i % 2 == 0) {
            line = QString("%1. %2").arg(i / 2 + 1, 3).arg(mv, -6);
        } else {
            text += line + mv + "\n";
            line.clear();
        }
    }
    if (!line.isEmpty()) text += line + "\n";

    QSaveFile txt(base_ + ".txt");
    if (txt.open(QIODevice::WriteOnly)) {
        txt.write(text.toUtf8());
        txt.commit();
    }

    QJsonObject head;
    head["started"] = started_;
    head["mode"] = mode_;
    head["network"] = net_;
    head["result"] = finished_ ? (result_ > 0.5 ? "white" : result_ < -0.5 ? "black" : "draw")
                               : QJsonValue();
    QJsonArray rows;
    for (int i = 0; i < plies_.size(); ++i) {
        QJsonObject row;
        row["ply"] = i;
        row["uci"] = QString::fromStdString(move_uci(plies_[i].move));
        row["wr"] = std::round((plies_[i].eval - 0.5) * 200.0) / 100.0;
        rows.append(row);
    }
    QJsonObject root;
    root["head"] = head;
    root["plies"] = rows;
    QSaveFile js(base_ + ".json");
    if (js.open(QIODevice::WriteOnly)) {
        js.write(QJsonDocument(root).toJson(QJsonDocument::Indented));
        js.commit();
    }
}
