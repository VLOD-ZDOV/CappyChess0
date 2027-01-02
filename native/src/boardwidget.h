// 10x8 board with vector piece glyphs, drag-and-drop, on-board promotion,
// ranked arrows with score badges, PV hover preview, and wheel navigation.

#pragma once

#include <QPointF>
#include <QVector>
#include <QWidget>

#include <vector>

#include "search.h"

class BoardWidget : public QWidget {
    Q_OBJECT
public:
    enum class PieceStyle { Merida = 0, Unicode = 1 };

    explicit BoardWidget(QWidget* parent = nullptr);

    void set_pieces(const std::vector<int>& triples);
    void set_legal(const std::vector<uint32_t>& moves);
    void set_side(int side);
    void set_last_move(uint32_t move, bool has);
    void set_arrows(const QVector<MoveStat>& moves);
    void set_preview(const QVector<uint32_t>& pv);
    void set_flipped(bool flipped);
    void set_piece_style(PieceStyle style);
    PieceStyle piece_style() const { return piece_style_; }
    void set_interactive(bool on) { v_.interactive = on; }
    void clear_selection();
    bool cancel_promotion();
    bool flipped() const { return v_.flipped; }

signals:
    void move_chosen(uint32_t move);
    void wheel_step(int delta);

protected:
    void paintEvent(QPaintEvent*) override;
    void mousePressEvent(QMouseEvent*) override;
    void mouseMoveEvent(QMouseEvent*) override;
    void mouseReleaseEvent(QMouseEvent*) override;
    void wheelEvent(QWheelEvent*) override;

private:
    struct PromoChoice {
        int sq = -1;
        uint32_t move = 0;
        int ptype = 0;
    };

    struct Visual {
        std::vector<int> pieces;          // (colour, type, square) triples
        std::vector<uint32_t> legal;
        QVector<MoveStat> arrows;
        QVector<uint32_t> preview;
        uint32_t last_move = 0;
        bool has_last = false;
        int selected = -1;
        int side = 0;
        bool flipped = false;
        bool interactive = true;
    } v_;

    QPointF square_center(int sq) const;
    QRectF square_rect(int sq) const;
    int square_at(const QPointF& p) const;
    bool movable(int sq) const;
    bool try_move(int frm, int to);

    void draw_piece(QPainter& p, const QPointF& center, double scale_cell,
                    int colour, int type, double opacity = 1.0) const;
    void draw_targets(QPainter& p) const;
    void draw_arrow(QPainter& p, int f, int t, const QColor& color, int rank,
                    double alpha_override = -1.0, double width_override = -1.0) const;
    void draw_badge(QPainter& p, const QPointF& center, const QString& label,
                    const QColor& color, bool big) const;
    void draw_preview(QPainter& p) const;

    QPointF origin_;
    double cell_ = 0.0;

    int drag_from_ = -1;
    QPointF drag_pos_;
    bool has_drag_pos_ = false;
    QPointF press_pos_;
    bool has_press_pos_ = false;

    std::vector<PromoChoice> promo_;
    int promo_hover_ = -1;
    PieceStyle piece_style_ = PieceStyle::Merida;
};
