#include "analysispanel.h"

#include <QFontDatabase>
#include <QFontMetrics>
#include <QLocale>
#include <QMouseEvent>
#include <QPainter>
#include <QScrollArea>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

#include "engine.h"
#include "theme.h"

namespace {

QFont make_ui_font(double pt, bool bold = false, bool mono = false) {
    QFont f;
    if (mono) {
        f = QFontDatabase::systemFont(QFontDatabase::FixedFont);
    } else {
        f.setFamilies({"Segoe UI", "Inter", "Noto Sans", "DejaVu Sans", "Arial"});
    }
    f.setPointSizeF(pt);
    f.setBold(bold);
    return f;
}

}  // namespace

EvalBar::EvalBar(QWidget* parent) : QWidget(parent) {
    setFixedWidth(30);
    setToolTip("Нет оценки");
}

void EvalBar::set_eval(double winrate_white, int mate_in, bool known) {
    wr_ = std::clamp(winrate_white, 0.0, 1.0);
    mate_in_ = mate_in;
    known_ = known;
    setToolTip(known ? QString("Ожидаемый счёт — белые %1%, чёрные %2%")
                           .arg(wr_ * 100.0, 0, 'f', 1)
                           .arg((1.0 - wr_) * 100.0, 0, 'f', 1)
                     : QStringLiteral("Нет оценки"));
    update();
}

void EvalBar::set_flipped(bool flipped) {
    flipped_ = flipped;
    update();
}

void EvalBar::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    const int h = height();
    const int w = width();
    p.fillRect(rect(), QColor("#1a1a1a"));

    const int wh = static_cast<int>(std::lround(h * wr_));
    const QColor light = known_ ? QColor("#ececec") : QColor("#5a5a5a");
    if (flipped_) {
        p.fillRect(0, 0, w, wh, light);
    } else {
        p.fillRect(0, h - wh, w, wh, light);
    }

    p.setPen(QPen(QColor(theme::ACCENT), 1, Qt::DashLine));
    p.drawLine(0, h / 2, w, h / 2);
    p.setPen(QPen(QColor(theme::BORDER), 1));
    p.setBrush(Qt::NoBrush);
    p.drawRect(0, 0, w - 1, h - 1);
    if (!known_) return;

    bool white_leads = wr_ >= 0.5;
    QString label;
    if (mate_in_ != 0) {
        label = QString("#%1").arg(std::abs(mate_in_));
        white_leads = mate_in_ > 0;
    } else {
        const double lead = white_leads ? wr_ : (1.0 - wr_);
        label = QString::number(lead * 100.0, 'f', 0);
    }
    p.setFont(make_ui_font(8.5, true));
    const bool at_bottom = (white_leads != flipped_);
    p.setPen(white_leads ? QColor("#1a1a1a") : QColor("#ececec"));
    if (at_bottom) {
        p.drawText(QRect(0, h - 22, w, 18), Qt::AlignCenter, label);
    } else {
        p.drawText(QRect(0, 4, w, 18), Qt::AlignCenter, label);
    }
}

InfoBox::InfoBox(QWidget* parent) : QWidget(parent) {
    setMouseTracking(true);
    setMinimumWidth(300);
}

void InfoBox::set_moves(const QVector<MoveStat>& moves, const QString& message) {
    rows_ = moves.mid(0, MAX_ROWS);
    if (!message.isEmpty()) message_ = message;
    setMinimumHeight(std::max<int>(1, rows_.size()) * ROW_H + 4);
    if (hover_ >= rows_.size()) {
        hover_ = -1;
        emit hover_pv({});
    } else if (hover_ >= 0) {
        emit hover_pv(rows_[hover_].pv_moves);
    }
    update();
}

int InfoBox::row_at(int y) const {
    if (y < 2) return -1;
    const int i = (y - 2) / ROW_H;
    return (i >= 0 && i < rows_.size()) ? i : -1;
}

void InfoBox::mouseMoveEvent(QMouseEvent* ev) {
    const int h = row_at(static_cast<int>(ev->position().y()));
    if (h != hover_) {
        hover_ = h;
        setCursor(h >= 0 ? Qt::PointingHandCursor : Qt::ArrowCursor);
        emit hover_pv(h >= 0 ? rows_[h].pv_moves : QVector<uint32_t>{});
        update();
    }
}

void InfoBox::leaveEvent(QEvent*) {
    if (hover_ >= 0) {
        hover_ = -1;
        setCursor(Qt::ArrowCursor);
        emit hover_pv({});
        update();
    }
}

void InfoBox::mousePressEvent(QMouseEvent* ev) {
    const int i = row_at(static_cast<int>(ev->position().y()));
    if (i >= 0 && ev->button() == Qt::LeftButton) {
        hover_ = -1;
        emit hover_pv({});
        emit move_activated(rows_[i].move);
    }
}

void InfoBox::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.fillRect(rect(), QColor(theme::BG2));
    const int w = width();

    if (rows_.isEmpty()) {
        p.setPen(QColor("#7a7a7a"));
        p.setFont(make_ui_font(10));
        p.drawText(rect().adjusted(12, 12, -12, -12), Qt::AlignCenter | Qt::TextWordWrap, message_);
        return;
    }

    const QFont f_move = make_ui_font(11.5, true, true);
    const QFont f_score = make_ui_font(12.5, true);
    const QFont f_stats = make_ui_font(8);
    const QFont f_pv = make_ui_font(8, false, true);
    const QLocale loc = QLocale::c();

    for (int i = 0; i < rows_.size(); ++i) {
        const MoveStat& d = rows_[i];
        const int y = 2 + i * ROW_H;
        const QRect row(0, y, w, ROW_H);
        if (i == hover_) {
            p.fillRect(row, QColor(theme::BG3));
        } else if (i % 2) {
            p.fillRect(row, QColor("#282828"));
        }

        const QColor color = (i < 5) ? theme::RANK_COLORS[i] : QColor("#7a7a7a");
        p.fillRect(QRect(0, y + 2, 4, ROW_H - 4), color);

        p.setPen(QColor(theme::FG));
        p.setFont(f_move);
        p.drawText(QRect(14, y + 4, 110, 20), Qt::AlignVCenter | Qt::AlignLeft,
                   QString::fromStdString(move_uci(d.move)) + d.move_mark);

        p.setFont(f_score);
        p.setPen(i < 5 ? color.lighter(125) : QColor(theme::FG_DIM));
        const QString score =
            d.mate ? QStringLiteral("мат") : QString("%1%").arg((d.q + 1.0) * 50.0, 0, 'f', 1);
        p.drawText(QRect(w - 110, y + 3, 100, 22), Qt::AlignVCenter | Qt::AlignRight, score);

        p.setPen(QColor(theme::FG_DIM));
        p.setFont(f_stats);
        const QString q_str = QString("%1%2").arg(d.q >= 0 ? "+" : "").arg(d.q, 0, 'f', 3);
        const QString stats = QString("N %1 (%2%)   P %3%   Q %4   D %5%")
                                  .arg(loc.toString(d.visits))
                                  .arg(d.frac * 100.0, 0, 'f', 0)
                                  .arg(d.prior * 100.0, 0, 'f', 1)
                                  .arg(q_str)
                                  .arg(d.d * 100.0, 0, 'f', 0);
        p.drawText(QRect(14, y + 23, w - 24, 14), Qt::AlignVCenter | Qt::AlignLeft, stats);

        if (!d.pv.isEmpty()) {
            p.setPen(QColor("#8fa9c2"));
            p.setFont(f_pv);
            const QRect pv_rect(14, y + 37, w - 24, 13);
            const QString pv_str = p.fontMetrics().elidedText(d.pv, Qt::ElideRight, pv_rect.width());
            p.drawText(pv_rect, Qt::AlignVCenter | Qt::AlignLeft, pv_str);
        }

        const double win = d.w;
        const double loss = d.l;
        const double draw = std::max(0.0, 1.0 - win - loss);
        const double bx = 14.0;
        const double bw = std::max(0.0, static_cast<double>(w - 24));
        const double by = y + ROW_H - 7;
        const double ww = bw * win;
        const double dw = bw * draw;
        p.setPen(Qt::NoPen);
        p.setBrush(theme::W_COL);
        p.drawRect(QRectF(bx, by, ww, 4));
        p.setBrush(theme::D_COL);
        p.drawRect(QRectF(bx + ww, by, dw, 4));
        p.setBrush(theme::L_COL);
        p.drawRect(QRectF(bx + ww + dw, by, std::max(0.0, bw - ww - dw), 4));
    }
}

AnalysisPanel::AnalysisPanel(QWidget* parent) : QWidget(parent) {
    auto* lay = new QVBoxLayout(this);
    lay->setContentsMargins(0, 0, 0, 0);
    lay->setSpacing(0);

    scroll_ = new QScrollArea(this);
    scroll_->setWidgetResizable(true);
    scroll_->setFrameShape(QFrame::NoFrame);
    scroll_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);

    box_ = new InfoBox();
    scroll_->setWidget(box_);
    lay->addWidget(scroll_, 1);

    connect(box_, &InfoBox::move_activated, this, &AnalysisPanel::move_activated);
    connect(box_, &InfoBox::hover_pv, this, &AnalysisPanel::hover_pv);
}

void AnalysisPanel::set_thinking(bool on) {
    thinking_ = on;
    if (on) box_->set_moves({}, "Движок думает…");
}

void AnalysisPanel::set_message(const QString& title, const QString& subtitle) {
    thinking_ = false;
    const QString msg = subtitle.isEmpty() ? title : (title + "\n" + subtitle);
    box_->set_moves({}, msg);
}

void AnalysisPanel::show_idle() {
    thinking_ = false;
    box_->set_moves({}, "Анализ остановлен.\nПробел — запустить.");
}

void AnalysisPanel::clear() {
    thinking_ = false;
    box_->set_moves({}, "Анализ не запущен.\nНажмите ▶ Анализ или Пробел.");
}

void AnalysisPanel::show_result(const SearchResult& r) {
    if (thinking_) return;
    if (r.game_over) {
        const QString msg = std::abs(r.result) < 1e-6f
                                ? "ничья"
                                : (r.result > 0.0f ? "белые выиграли" : "чёрные выиграли");
        box_->set_moves({}, "Партия окончена: " + msg);
        return;
    }
    box_->set_moves(r.moves, "нет анализа");
}
