// Winrate graph: sparse per-ply evaluations, click/drag to seek.

#pragma once

#include <QMap>
#include <QWidget>

class EvalGraph : public QWidget {
    Q_OBJECT
public:
    explicit EvalGraph(QWidget* parent = nullptr);

    // evals maps ply -> White's winrate in 0..1; cursor marks the current ply.
    void set_data(const QMap<int, double>& evals, int cursor, int total_plies);
    void clear();

signals:
    void seek(int ply);

protected:
    void paintEvent(QPaintEvent*) override;
    void mousePressEvent(QMouseEvent*) override;
    void mouseMoveEvent(QMouseEvent*) override;

private:
    static constexpr int PAD_L = 30;
    static constexpr int PAD_R = 8;
    static constexpr int PAD_T = 6;
    static constexpr int PAD_B = 16;

    double x_of(int ply) const;
    double y_of(double wr) const;
    int ply_at(double x) const;

    QMap<int, double> evals_;
    int cursor_ = 0;
    int total_plies_ = 1;
};
