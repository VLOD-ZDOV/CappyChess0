// Vertical Nibbler-style EvalBar and custom-painted ranked InfoBox inside AnalysisPanel.

#pragma once

#include <QVector>
#include <QWidget>

#include "search.h"

class QScrollArea;

class EvalBar : public QWidget {
    Q_OBJECT
public:
    explicit EvalBar(QWidget* parent = nullptr);
    void set_eval(double winrate_white, int mate_in = 0, bool known = true,
                  bool has_cp = false, int cp_white = 0);
    void set_flipped(bool flipped);

protected:
    void paintEvent(QPaintEvent*) override;

private:
    double wr_ = 0.5;
    int mate_in_ = 0;  // 0 = none, >0 = white mates, <0 = black mates
    bool has_cp_ = false;
    int cp_white_ = 0;
    bool flipped_ = false;
    bool known_ = false;
};

class InfoBox : public QWidget {
    Q_OBJECT
public:
    static constexpr int MAX_ROWS = 12;
    static constexpr int ROW_H = 60;

    explicit InfoBox(QWidget* parent = nullptr);
    void set_moves(const QVector<MoveStat>& moves, const QString& message = {});

signals:
    void move_activated(uint32_t move);
    void hover_pv(const QVector<uint32_t>& pv);

protected:
    void paintEvent(QPaintEvent*) override;
    void mouseMoveEvent(QMouseEvent*) override;
    void leaveEvent(QEvent*) override;
    void mousePressEvent(QMouseEvent*) override;

private:
    int row_at(int y) const;

    QVector<MoveStat> rows_;
    int hover_ = -1;
    QString message_ = "нет анализа";
};

class AnalysisPanel : public QWidget {
    Q_OBJECT
public:
    explicit AnalysisPanel(QWidget* parent = nullptr);

    void show_result(const SearchResult& r);
    void clear();

    // Play mode: the engine's own analysis is not shown while it thinks.
    void set_thinking(bool on);
    void set_message(const QString& title, const QString& subtitle);
    void show_idle();

signals:
    void move_activated(uint32_t move);
    void hover_pv(const QVector<uint32_t>& pv);

private:
    QScrollArea* scroll_ = nullptr;
    InfoBox* box_ = nullptr;
    bool thinking_ = false;
};
