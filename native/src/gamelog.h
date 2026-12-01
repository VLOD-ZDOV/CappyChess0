// Game log for games played in the GUI: a readable .txt and a machine-readable
// .json next to it, written atomically after every move so a crash keeps the game.

#pragma once

#include <QString>
#include <QVector>

class GameLog {
public:
    void start(const QString& mode, const QString& net_name);
    void reset();
    bool active() const { return active_; }

    void set_move(int ply, uint32_t move, double eval_white);
    void finish(double result_white);

    QString directory() const { return dir_; }

private:
    struct Ply {
        uint32_t move = 0;
        double eval = 0.5;  // White's winrate after the move
    };
    void flush();

    bool active_ = false;
    QString mode_;
    QString net_;
    QString base_;  // path without extension
    QString dir_;
    QString started_;
    QVector<Ply> plies_;
    double result_ = 0.0;
    bool finished_ = false;
};
