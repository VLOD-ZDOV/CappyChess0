#include "evalgraph.h"

#include <QMouseEvent>
#include <QPainter>
#include <QPolygonF>

#include <algorithm>
#include <cmath>

#include "theme.h"

EvalGraph::EvalGraph(QWidget* parent) : QWidget(parent) {
    setFixedHeight(110);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    setCursor(Qt::PointingHandCursor);
    setToolTip("Ожидаемый счёт белых по ходам партии. Щелчок — перейти к позиции.");
}

void EvalGraph::set_data(const QMap<int, double>& evals, int cursor, int total_plies) {
    evals_ = evals;
    cursor_ = cursor;
    total_plies_ = std::max(1, total_plies);
    update();
}

void EvalGraph::clear() {
    evals_.clear();
    cursor_ = 0;
    total_plies_ = 1;
    update();
}

double EvalGraph::x_of(int ply) const {
    return PAD_L + (ply / static_cast<double>(std::max(1, total_plies_))) *
                       std::max(1, width() - PAD_L - PAD_R);
}

double EvalGraph::y_of(double wr) const {
    return PAD_T + (1.0 - std::clamp(wr, 0.0, 1.0)) * std::max(1, height() - PAD_T - PAD_B);
}

int EvalGraph::ply_at(double x) const {
    const double span = std::max(1, width() - PAD_L - PAD_R);
    const double frac = (x - PAD_L) / span;
    return std::clamp(static_cast<int>(std::lround(frac * total_plies_)), 0, total_plies_);
}

void EvalGraph::mousePressEvent(QMouseEvent* ev) {
    if (ev->button() == Qt::LeftButton) emit seek(ply_at(ev->position().x()));
}

void EvalGraph::mouseMoveEvent(QMouseEvent* ev) {
    if (ev->buttons() & Qt::LeftButton) emit seek(ply_at(ev->position().x()));
}

void EvalGraph::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    const int h = height();
    const int w = width();
    p.fillRect(rect(), QColor(theme::BG2));

    const int x0 = PAD_L;
    const int x1 = w - PAD_R;

    QFont f = p.font();
    f.setPointSizeF(7.0);
    p.setFont(f);

    struct Grid {
        double wr;
        Qt::PenStyle style;
    };
    for (const Grid& g : {Grid{0.75, Qt::DotLine}, Grid{0.50, Qt::DashLine},
                          Grid{0.25, Qt::DotLine}}) {
        const double y = y_of(g.wr);
        p.setPen(QPen(QColor("#474747"), 1, g.style));
        p.drawLine(QPointF(x0, y), QPointF(x1, y));
        p.setPen(QColor("#7a7a7a"));
        p.drawText(QRectF(0, y - 7, x0 - 4, 14), Qt::AlignRight | Qt::AlignVCenter,
                   QString::number(static_cast<int>(g.wr * 100)));
    }

    // Move numbers on the X axis.
    const double n_moves = total_plies_ / 2.0;
    const int step =
        std::max(1, static_cast<int>(std::ceil(n_moves / std::max(1.0, (x1 - x0) / 45.0) / 5.0)) *
                        5);
    p.setPen(QColor("#7a7a7a"));
    for (int mv = step; mv <= static_cast<int>(n_moves); mv += step) {
        const double x = x_of(mv * 2);
        p.drawText(QRectF(x - 15, h - PAD_B, 30, PAD_B), Qt::AlignCenter, QString::number(mv));
    }

    if (!evals_.isEmpty()) {
        QPolygonF poly;
        poly.reserve(evals_.size());
        for (auto it = evals_.constBegin(); it != evals_.constEnd(); ++it)
            poly << QPointF(x_of(it.key()), y_of(it.value()));

        const double mid = y_of(0.5);
        QPolygonF area;
        area << QPointF(poly.first().x(), mid);
        for (const QPointF& pt : poly) area << pt;
        area << QPointF(poly.last().x(), mid);

        p.setPen(Qt::NoPen);
        p.save();
        p.setClipRect(QRectF(0, 0, w, mid));
        p.setBrush(QColor(236, 236, 236, 70));
        p.drawPolygon(area);
        p.restore();

        p.save();
        p.setClipRect(QRectF(0, mid, w, h - mid));
        p.setBrush(QColor(0, 0, 0, 110));
        p.drawPolygon(area);
        p.restore();

        p.setPen(QPen(QColor(theme::ACCENT), 1.6));
        p.setBrush(Qt::NoBrush);
        if (poly.size() > 1) p.drawPolyline(poly);

        if (poly.size() < 120) {
            p.setPen(Qt::NoPen);
            p.setBrush(QColor("#eaeaea"));
            for (const QPointF& pt : poly) p.drawEllipse(pt, 2.2, 2.2);
        }
    } else {
        p.setPen(QColor("#6f6f6f"));
        QFont f2 = p.font();
        f2.setPointSizeF(8.0);
        p.setFont(f2);
        p.drawText(QRectF(x0, 0, x1 - x0, h - PAD_B), Qt::AlignCenter,
                   "Оценки позиций появятся здесь по мере анализа");
    }

    const double cx = x_of(cursor_);
    p.setPen(QPen(QColor("#e8c84a"), 1.5));
    p.drawLine(QPointF(cx, 0), QPointF(cx, h - PAD_B));
}
