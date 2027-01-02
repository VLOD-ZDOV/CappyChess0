#include "boardwidget.h"

#include <QFontDatabase>
#include <QFontMetrics>
#include <QHash>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPixmap>
#include <QPolygonF>
#include <QSvgRenderer>
#include <QWheelEvent>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <unordered_set>
#include <utility>

#include "theme.h"

namespace {

constexpr double KING_H = 0.80;  // king height as a fraction of a cell
constexpr double BASE = 0.40;    // bottom of the pieces below the cell centre

QChar glyph_for(int ptype) {
    switch (ptype) {
        case 0: return QChar(0x265F);  // pawn
        case 1: return QChar(0x265E);  // knight
        case 2: return QChar(0x265D);  // bishop
        case 3: return QChar(0x265C);  // rook
        case 4: return QChar(0x265B);  // queen
        case 7: return QChar(0x265A);  // king
        default: return QChar(0x265F);
    }
}

QString pick_font_family() {
    static const QStringList candidates = {"DejaVu Sans", "Segoe UI Symbol", "Noto Sans Symbols2",
                                           "Noto Sans Symbols 2", "Arial Unicode MS", "FreeSerif"};
    const QStringList families = QFontDatabase::families();
    for (const QString& fam : candidates) {
        if (!families.contains(fam)) continue;
        QFont f(fam, 40);
        QFontMetrics fm(f);
        bool ok = fm.inFont(QChar(0x265F)) && fm.inFont(QChar(0x265E)) && fm.inFont(QChar(0x265D)) &&
                  fm.inFont(QChar(0x265C)) && fm.inFont(QChar(0x265B)) && fm.inFont(QChar(0x265A));
        if (ok) return fam;
    }
    return QFont().defaultFamily();
}

double subpath_area(const QPolygonF& q) {
    double a = 0.0;
    int n = q.size();
    for (int i = 0; i < n; ++i) {
        const QPointF& p = q[i];
        const QPointF& r = q[(i + 1) % n];
        a += p.x() * r.y() - r.x() * p.y();
    }
    return 0.5 * a;
}

struct Layer {
    QPainterPath silhouette;
    QPainterPath glyph;
};

// One glyph split into a filled silhouette and the full contour set: the
// contours wound against the largest one are the inner details.
Layer make_layer(QChar ch, double scale, double cx, double bottom, const QString& family,
                 double unit_scale) {
    QFont font(family);
    font.setPixelSize(400);
    QPainterPath raw;
    raw.addText(0, 0, font, QString(ch));

    QRectF br = raw.boundingRect();
    const double s = unit_scale * scale;
    QList<QPolygonF> polys = raw.toSubpathPolygons();

    struct Item {
        QPolygonF poly;
        double area;
    };
    std::vector<Item> items;
    items.reserve(polys.size());
    for (const QPolygonF& poly : polys) {
        QPolygonF t;
        t.reserve(poly.size());
        for (const QPointF& pt : poly)
            t << QPointF((pt.x() - br.center().x()) * s + cx, (pt.y() - br.bottom()) * s + bottom);
        items.push_back(Item{t, subpath_area(t)});
    }
    if (items.empty()) return Layer{};
    int biggest = 0;
    for (size_t i = 0; i < items.size(); ++i)
        if (std::abs(items[i].area) > std::abs(items[biggest].area)) biggest = static_cast<int>(i);
    bool sign = items[biggest].area > 0;

    Layer out;
    out.glyph.setFillRule(Qt::WindingFill);
    out.silhouette.setFillRule(Qt::WindingFill);
    for (const Item& it : items) {
        if (it.area == 0.0 || it.poly.size() < 3) continue;
        out.glyph.addPolygon(it.poly);
        out.glyph.closeSubpath();
        if ((it.area > 0) == sign) {
            out.silhouette.addPolygon(it.poly);
            out.silhouette.closeSubpath();
        }
    }
    out.silhouette = out.silhouette.simplified();
    return out;
}

const std::vector<Layer>& layers_for(int ptype, const QString& family, double unit_scale) {
    static std::map<int, std::vector<Layer>> cache;
    auto it = cache.find(ptype);
    if (it != cache.end()) return it->second;
    std::vector<Layer> layers;
    if (ptype == 5) {  // archbishop: knight over bishop
        layers.push_back(make_layer(QChar(0x265E), 0.80, -0.15, 0.31, family, unit_scale));
        layers.push_back(make_layer(QChar(0x265D), 0.84, 0.14, BASE, family, unit_scale));
    } else if (ptype == 6) {  // chancellor: knight over rook
        layers.push_back(make_layer(QChar(0x265E), 0.80, -0.15, 0.31, family, unit_scale));
        layers.push_back(make_layer(QChar(0x265C), 0.74, 0.14, BASE, family, unit_scale));
    } else {
        layers.push_back(make_layer(glyph_for(ptype), 1.0, 0.0, BASE, family, unit_scale));
    }
    return cache.emplace(ptype, std::move(layers)).first->second;
}

double unit_scale_for(const QString& family) {
    QFont font(family);
    font.setPixelSize(400);
    QPainterPath king;
    king.addText(0, 0, font, QString(QChar(0x265A)));
    double h = king.boundingRect().height();
    return h > 0 ? KING_H / h : 1.0 / 400.0;
}

const char* piece_letter(int ptype) {
    switch (ptype) {
        case 0: return "P";
        case 1: return "N";
        case 2: return "B";
        case 3: return "R";
        case 4: return "Q";
        case 5: return "A";
        case 6: return "C";
        case 7: return "K";
        default: return "P";
    }
}

QSvgRenderer* merida_renderer(int colour, int ptype) {
    static std::array<std::unique_ptr<QSvgRenderer>, 16> renderers;
    const int idx = ((colour == 0) ? 0 : 8) + std::clamp(ptype, 0, 7);
    if (!renderers[static_cast<size_t>(idx)]) {
        const QString path = QString(":/pieces/merida/%1%2.svg")
                                 .arg(colour == 0 ? "w" : "b")
                                 .arg(piece_letter(ptype));
        auto r = std::make_unique<QSvgRenderer>(path);
        renderers[static_cast<size_t>(idx)] = std::move(r);
    }
    return renderers[static_cast<size_t>(idx)].get();
}

const QPixmap& merida_pixmap(int colour, int ptype, int px_size) {
    static QHash<uint64_t, QPixmap> cache;
    const int clamped = std::clamp(px_size, 16, 512);
    const uint64_t key = (static_cast<uint64_t>(clamped) << 8) |
                         (static_cast<uint64_t>(colour == 0 ? 0 : 8) + std::clamp(ptype, 0, 7));
    auto it = cache.find(key);
    if (it != cache.end()) return it.value();
    if (cache.size() > 160) cache.clear();

    QPixmap pm(clamped, clamped);
    pm.fill(Qt::transparent);
    if (QSvgRenderer* r = merida_renderer(colour, ptype); r && r->isValid()) {
        QPainter rp(&pm);
        rp.setRenderHint(QPainter::Antialiasing, true);
        rp.setRenderHint(QPainter::SmoothPixmapTransform, true);
        r->render(&rp, QRectF(0, 0, clamped, clamped));
    }
    return cache.insert(key, pm).value();
}

QString format_badge_label(const MoveStat& s) {
    if (s.is_uci) {
        if (s.mate_in != 0) {
            return (s.mate_in > 0) ? QString("#%1").arg(s.mate_in)
                                   : QString("-#%1").arg(-s.mate_in);
        }
        if (s.has_cp) {
            const double pawns = s.cp / 100.0;
            return QString("%1%2").arg(pawns >= 0.0 ? "+" : "").arg(pawns, 0, 'f', 1);
        }
    }
    return s.mate ? QStringLiteral("мат")
                  : QString("%1%").arg((s.q + 1.0) * 50.0, 0, 'f', 0);
}

}  // namespace

BoardWidget::BoardWidget(QWidget* parent) : QWidget(parent) {
    setMinimumSize(420, 336);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    setMouseTracking(true);
    setFocusPolicy(Qt::ClickFocus);
}

QRectF BoardWidget::square_rect(int sq) const {
    int file = sq % BOARD_FILES;
    int rank = sq / BOARD_FILES;
    int col = v_.flipped ? BOARD_FILES - 1 - file : file;
    int row = v_.flipped ? rank : BOARD_RANKS - 1 - rank;
    return QRectF(origin_.x() + col * cell_, origin_.y() + row * cell_, cell_, cell_);
}

QPointF BoardWidget::square_center(int sq) const {
    return square_rect(sq).center();
}

int BoardWidget::square_at(const QPointF& p) const {
    if (cell_ <= 0) return -1;
    int col = static_cast<int>(std::floor((p.x() - origin_.x()) / cell_));
    int row = static_cast<int>(std::floor((p.y() - origin_.y()) / cell_));
    if (col < 0 || col >= BOARD_FILES || row < 0 || row >= BOARD_RANKS) return -1;
    int file = v_.flipped ? BOARD_FILES - 1 - col : col;
    int rank = v_.flipped ? row : BOARD_RANKS - 1 - row;
    return rank * BOARD_FILES + file;
}

void BoardWidget::set_pieces(const std::vector<int>& triples) {
    v_.pieces = triples;
    drag_from_ = -1;
    has_drag_pos_ = false;
    promo_.clear();
    promo_hover_ = -1;
    update();
}

void BoardWidget::set_legal(const std::vector<uint32_t>& moves) {
    v_.legal = moves;
    update();
}

void BoardWidget::set_side(int side) {
    if (v_.side != side) v_.selected = -1;
    v_.side = side;
    update();
}

void BoardWidget::set_last_move(uint32_t move, bool has) {
    v_.last_move = move;
    v_.has_last = has;
    update();
}

void BoardWidget::set_arrows(const QVector<MoveStat>& moves) {
    v_.arrows = moves;
    update();
}

void BoardWidget::set_preview(const QVector<uint32_t>& pv) {
    v_.preview = pv;
    update();
}

void BoardWidget::set_flipped(bool flipped) {
    v_.flipped = flipped;
    update();
}

void BoardWidget::set_piece_style(PieceStyle style) {
    if (piece_style_ == style) return;
    piece_style_ = style;
    update();
}

void BoardWidget::clear_selection() {
    v_.selected = -1;
    v_.preview.clear();
    drag_from_ = -1;
    has_drag_pos_ = false;
    promo_.clear();
    promo_hover_ = -1;
    update();
}

bool BoardWidget::cancel_promotion() {
    if (promo_.empty()) return false;
    promo_.clear();
    promo_hover_ = -1;
    update();
    return true;
}

bool BoardWidget::movable(int sq) const {
    for (uint32_t m : v_.legal)
        if (static_cast<int>(move_from(m)) == sq) return true;
    return false;
}

bool BoardWidget::try_move(int frm, int to) {
    std::vector<uint32_t> matching;
    for (uint32_t m : v_.legal)
        if (static_cast<int>(move_from(m)) == frm && static_cast<int>(move_to(m)) == to)
            matching.push_back(m);
    if (matching.empty()) return false;

    if (matching.size() > 1) {
        // Nibbler-style promotion overlay on the destination file.
        // Piece types (for glyphs): 4=Q, 6=C, 5=A, 3=R, 2=B, 1=N.
        // Packed move promo codes are ptype + 1: 5=Q, 7=C, 6=A, 4=R, 3=B, 2=N.
        static const int kOrder[] = {4, 6, 5, 3, 2, 1};
        int r = to / BOARD_FILES;
        const int f = to % BOARD_FILES;
        const int step = (r == 7) ? -1 : 1;
        promo_.clear();
        for (int ptype : kOrder) {
            const uint32_t promo_code = static_cast<uint32_t>(ptype + 1);
            for (uint32_t m : matching) {
                if (move_promo(m) == promo_code && r >= 0 && r < BOARD_RANKS) {
                    promo_.push_back(PromoChoice{r * BOARD_FILES + f, m, ptype});
                    r += step;
                    break;
                }
            }
        }
        v_.selected = -1;
        promo_hover_ = -1;
        update();
        return true;
    }

    v_.selected = -1;
    update();
    emit move_chosen(matching.front());
    return true;
}

void BoardWidget::mousePressEvent(QMouseEvent* ev) {
    if (!v_.interactive) return;
    if (!promo_.empty()) {
        const int sq = square_at(ev->position());
        uint32_t chosen = 0;
        bool found = false;
        for (const PromoChoice& ch : promo_) {
            if (ch.sq == sq) {
                chosen = ch.move;
                found = true;
                break;
            }
        }
        cancel_promotion();
        if (found && ev->button() == Qt::LeftButton) emit move_chosen(chosen);
        return;
    }

    if (ev->button() == Qt::RightButton) {
        v_.selected = -1;
        update();
        return;
    }
    if (ev->button() != Qt::LeftButton) return;

    const int sq = square_at(ev->position());
    if (sq < 0) return;

    if (v_.selected >= 0 && sq != v_.selected) {
        if (try_move(v_.selected, sq)) return;
    }

    if (movable(sq)) {
        v_.selected = sq;
        drag_from_ = sq;
        press_pos_ = ev->position();
        has_press_pos_ = true;
        has_drag_pos_ = false;
    } else {
        v_.selected = -1;
    }
    update();
}

void BoardWidget::mouseMoveEvent(QMouseEvent* ev) {
    if (!promo_.empty()) {
        const int sq = square_at(ev->position());
        int hot = -1;
        for (const PromoChoice& ch : promo_) {
            if (ch.sq == sq) {
                hot = sq;
                break;
            }
        }
        if (hot != promo_hover_) {
            promo_hover_ = hot;
            update();
        }
        return;
    }
    if (drag_from_ < 0 || !(ev->buttons() & Qt::LeftButton)) return;
    if (!has_drag_pos_ && has_press_pos_) {
        const QPointF d = ev->position() - press_pos_;
        if (std::abs(d.x()) + std::abs(d.y()) < 5.0) return;
    }
    drag_pos_ = ev->position();
    has_drag_pos_ = true;
    update();
}

void BoardWidget::mouseReleaseEvent(QMouseEvent* ev) {
    if (ev->button() != Qt::LeftButton) return;
    const int frm = drag_from_;
    const bool dragged = has_drag_pos_;
    drag_from_ = -1;
    has_drag_pos_ = false;
    has_press_pos_ = false;
    if (v_.interactive && frm >= 0 && dragged) {
        const int sq = square_at(ev->position());
        if (sq >= 0 && sq != frm && try_move(frm, sq)) return;
    }
    update();
}

void BoardWidget::wheelEvent(QWheelEvent* ev) {
    const int dy = ev->angleDelta().y();
    if (dy != 0) emit wheel_step(dy > 0 ? -1 : 1);
}

void BoardWidget::draw_piece(QPainter& p, const QPointF& center, double scale_cell,
                             int colour, int type, double opacity) const {
    if (piece_style_ == PieceStyle::Merida) {
        if (QSvgRenderer* r = merida_renderer(colour, type); r && r->isValid()) {
            const double sz = scale_cell * 0.94;
            const double dpr = devicePixelRatioF();
            const int px = static_cast<int>(std::lround(sz * dpr));
            const QPixmap& pm = merida_pixmap(colour, type, px);
            p.save();
            p.setOpacity(opacity);
            p.setRenderHint(QPainter::SmoothPixmapTransform, true);
            p.drawPixmap(QRectF(center.x() - sz * 0.5, center.y() - sz * 0.5, sz, sz), pm,
                         QRectF(0, 0, pm.width(), pm.height()));
            p.restore();
            return;
        }
    }

    static const QString family = pick_font_family();
    static const double unit_scale = unit_scale_for(family);

    const bool white = colour == 0;
    const QColor body = white ? QColor("#fafafa") : QColor("#262626");
    const QColor edge = white ? QColor("#151515") : QColor("#0a0a0a");
    const QColor detail = white ? QColor("#151515") : QColor("#d8d8d8");

    p.save();
    p.setOpacity(opacity);
    p.translate(center);
    p.scale(scale_cell, scale_cell);
    for (const Layer& layer : layers_for(type, family, unit_scale)) {
        p.setPen(QPen(edge, 0.034, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p.setBrush(white ? body : detail);
        p.drawPath(layer.silhouette);
        if (white) {
            p.setPen(QPen(detail, 0.022, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
            p.setBrush(Qt::NoBrush);
        } else {
            p.setPen(Qt::NoPen);
            p.setBrush(body);
        }
        p.drawPath(layer.glyph);
    }
    p.restore();
}

void BoardWidget::draw_targets(QPainter& p) const {
    std::unordered_set<int> occupied;
    for (size_t i = 0; i + 2 < v_.pieces.size(); i += 3)
        occupied.insert(v_.pieces[i + 2]);

    int best_dest = -1;
    for (const MoveStat& s : v_.arrows) {
        if (static_cast<int>(move_from(s.move)) == v_.selected) {
            best_dest = static_cast<int>(move_to(s.move));
            break;
        }
    }

    std::unordered_set<int> seen;
    for (uint32_t m : v_.legal) {
        if (static_cast<int>(move_from(m)) != v_.selected) continue;
        const int ts = static_cast<int>(move_to(m));
        if (!seen.insert(ts).second) continue;

        const QPointF c = square_center(ts);
        const bool is_best = (ts == best_dest);
        const QColor col = is_best ? QColor(58, 166, 85, 190) : QColor(0, 0, 0, 60);
        if (occupied.count(ts)) {
            p.setPen(QPen(col, cell_ * 0.07));
            p.setBrush(Qt::NoBrush);
            p.drawEllipse(c, cell_ * 0.44, cell_ * 0.44);
        } else {
            p.setPen(Qt::NoPen);
            p.setBrush(col);
            const double r = cell_ * (is_best ? 0.16 : 0.13);
            p.drawEllipse(c, r, r);
        }
    }
}

void BoardWidget::draw_arrow(QPainter& p, int f, int t, const QColor& color, int rank,
                             double alpha_override, double width_override) const {
    const QPointF s = square_center(f);
    const QPointF e = square_center(t);
    const double dx = e.x() - s.x();
    const double dy = e.y() - s.y();
    if (std::hypot(dx, dy) < 1.0) return;

    const double ang = std::atan2(dy, dx);
    const double a = alpha_override >= 0.0 ? alpha_override : std::max(0.40, 0.92 - rank * 0.14);
    const double wf = width_override >= 0.0 ? width_override : std::max(0.45, 1.0 - rank * 0.14);
    QColor c(color);
    c.setAlphaF(a);

    const double width = std::max(3.0, cell_ * 0.15 * wf);
    const double head = std::max(9.0, cell_ * 0.36 * wf);
    const QPointF tip(e.x() - std::cos(ang) * cell_ * 0.06, e.y() - std::sin(ang) * cell_ * 0.06);
    const QPointF base(tip.x() - std::cos(ang) * head, tip.y() - std::sin(ang) * head);
    const double nx = -std::sin(ang);
    const double ny = std::cos(ang);
    const double hw = width / 2.0;
    const double hh = head * 0.62;
    const QPointF start(s.x() + std::cos(ang) * cell_ * 0.12,
                        s.y() + std::sin(ang) * cell_ * 0.12);

    QPolygonF poly;
    poly << QPointF(start.x() + nx * hw, start.y() + ny * hw)
         << QPointF(base.x() + nx * hw, base.y() + ny * hw)
         << QPointF(base.x() + nx * hh, base.y() + ny * hh)
         << tip
         << QPointF(base.x() - nx * hh, base.y() - ny * hh)
         << QPointF(base.x() - nx * hw, base.y() - ny * hw)
         << QPointF(start.x() - nx * hw, start.y() - ny * hw);
    p.setPen(Qt::NoPen);
    p.setBrush(c);
    p.drawPolygon(poly);
}

void BoardWidget::draw_badge(QPainter& p, const QPointF& center, const QString& label,
                             const QColor& color, bool big) const {
    QFont font = p.font();
    font.setBold(true);
    font.setPixelSize(std::max(10, static_cast<int>(cell_ * (big ? 0.19 : 0.16))));
    p.setFont(font);
    const QFontMetrics fm(font);
    const double tw = fm.horizontalAdvance(label) + cell_ * 0.12;
    const double th = fm.height() + 2.0;
    const QRectF box(center.x() - tw / 2.0, center.y() - th / 2.0, tw, th);
    QColor fill = color.darker(165);
    fill.setAlpha(235);
    p.setBrush(fill);
    p.setPen(QPen(color.lighter(135), 1.2));
    p.drawRoundedRect(box, th / 2.6, th / 2.6);
    p.setPen(QColor("#ffffff"));
    p.drawText(box, Qt::AlignCenter, label);
}

void BoardWidget::draw_preview(QPainter& p) const {
    const int stm = v_.side;
    const int count = std::min<int>(8, v_.preview.size());
    for (int k = count - 1; k >= 0; --k) {
        const uint32_t m = v_.preview[k];
        const int f = static_cast<int>(move_from(m));
        const int t = static_cast<int>(move_to(m));
        const int mover = (k % 2 == 0) ? stm : (1 - stm);
        QColor col = (k == 0) ? theme::RANK_COLORS[0]
                              : (mover == 0 ? QColor("#f2f2f2") : QColor("#1e1e1e"));
        draw_arrow(p, f, t, col, 0,
                   std::max(0.45, 0.9 - k * 0.07),
                   std::max(0.50, 0.9 - k * 0.06));
    }
    for (int k = 0; k < count; ++k) {
        const uint32_t m = v_.preview[k];
        const QPointF s = square_center(static_cast<int>(move_from(m)));
        const QPointF e = square_center(static_cast<int>(move_to(m)));
        const QPointF mid(s.x() + (e.x() - s.x()) * 0.55, s.y() + (e.y() - s.y()) * 0.55);
        const int mover = (k % 2 == 0) ? stm : (1 - stm);
        const QColor bg = (mover == 0) ? QColor("#f2f2f2") : QColor("#1e1e1e");
        const QColor fg = (mover == 0) ? QColor("#1e1e1e") : QColor("#f2f2f2");
        const double r = std::max(8.0, cell_ * 0.14);
        p.setPen(QPen(QColor("#777777"), 1.0));
        p.setBrush(bg);
        p.drawEllipse(mid, r, r);
        QFont font = p.font();
        font.setBold(true);
        font.setPixelSize(std::max(9, static_cast<int>(r * 1.2)));
        p.setFont(font);
        p.setPen(fg);
        p.drawText(QRectF(mid.x() - r, mid.y() - r, 2 * r, 2 * r), Qt::AlignCenter,
                   QString::number(k + 1));
    }
}

void BoardWidget::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);

    cell_ = std::max(8.0, std::min(width() / static_cast<double>(BOARD_FILES),
                                   height() / static_cast<double>(BOARD_RANKS)));
    const double board_w = cell_ * BOARD_FILES;
    const double board_h = cell_ * BOARD_RANKS;
    origin_ = QPointF((width() - board_w) / 2.0, (height() - board_h) / 2.0);

    p.fillRect(rect(), QColor(theme::BG));

    QFont coord_font = p.font();
    coord_font.setBold(true);
    coord_font.setPixelSize(std::max(9, static_cast<int>(cell_ * 0.15)));
    p.setFont(coord_font);

    const int last_from = v_.has_last ? static_cast<int>(move_from(v_.last_move)) : -1;
    const int last_to = v_.has_last ? static_cast<int>(move_to(v_.last_move)) : -1;

    for (int rank = 0; rank < BOARD_RANKS; ++rank) {
        for (int file = 0; file < BOARD_FILES; ++file) {
            const int sq = rank * BOARD_FILES + file;
            const QRectF r = square_rect(sq);
            const bool light = ((file + rank) % 2) == 1;
            p.fillRect(r, light ? theme::LIGHT_SQ : theme::DARK_SQ);
            if (v_.has_last && (sq == last_from || sq == last_to))
                p.fillRect(r, theme::HL_LAST);
            if (v_.selected == sq)
                p.fillRect(r, theme::HL_SEL);

            p.setPen(light ? theme::DARK_SQ : theme::LIGHT_SQ);
            const bool edge_rank = v_.flipped ? (rank == 7) : (rank == 0);
            const bool edge_file = v_.flipped ? (file == 9) : (file == 0);
            if (edge_rank) {
                p.drawText(r.adjusted(0, 0, -cell_ * 0.05, -cell_ * 0.02),
                           Qt::AlignBottom | Qt::AlignRight, QString(QChar('a' + file)));
            }
            if (edge_file) {
                p.drawText(r.adjusted(cell_ * 0.05, cell_ * 0.02, 0, 0),
                           Qt::AlignTop | Qt::AlignLeft, QString::number(rank + 1));
            }
        }
    }

    for (size_t i = 0; i + 2 < v_.pieces.size(); i += 3) {
        const int sq = v_.pieces[i + 2];
        const double op = (drag_from_ == sq && has_drag_pos_) ? 0.35 : 1.0;
        draw_piece(p, square_center(sq), cell_, v_.pieces[i], v_.pieces[i + 1], op);
    }

    if (v_.selected >= 0) draw_targets(p);

    if (!v_.preview.isEmpty()) {
        draw_preview(p);
    } else {
        struct RankedMove {
            int rank;
            const MoveStat* stat;
        };
        std::vector<RankedMove> shown;
        for (int g = 0; g < v_.arrows.size(); ++g) {
            const MoveStat& s = v_.arrows[g];
            if (!s.is_uci && s.visits <= 0) continue;
            if (v_.selected >= 0) {
                if (static_cast<int>(move_from(s.move)) == v_.selected)
                    shown.push_back(RankedMove{g, &s});
            } else if (shown.size() < 5) {
                shown.push_back(RankedMove{g, &s});
            }
        }
        for (auto it = shown.rbegin(); it != shown.rend(); ++it) {
            const QColor col = it->rank < 5 ? theme::RANK_COLORS[it->rank] : QColor("#7a7a7a");
            draw_arrow(p, static_cast<int>(move_from(it->stat->move)),
                       static_cast<int>(move_to(it->stat->move)), col, it->rank);
        }
        std::unordered_set<int> badge_targets;
        for (const RankedMove& rm : shown) {
            if (rm.rank > 2) continue;
            const int t = static_cast<int>(move_to(rm.stat->move));
            if (!badge_targets.insert(t).second) continue;
            const QColor col = rm.rank < 5 ? theme::RANK_COLORS[rm.rank] : QColor("#7a7a7a");
            draw_badge(p, square_center(t), format_badge_label(*rm.stat), col, rm.rank == 0);
        }
    }

    if (drag_from_ >= 0 && has_drag_pos_) {
        for (size_t i = 0; i + 2 < v_.pieces.size(); i += 3) {
            if (v_.pieces[i + 2] == drag_from_) {
                draw_piece(p, drag_pos_, cell_ * 1.05, v_.pieces[i], v_.pieces[i + 1], 1.0);
                break;
            }
        }
    }

    if (!promo_.empty()) {
        p.fillRect(QRectF(origin_.x(), origin_.y(), board_w, board_h), QColor(0, 0, 0, 150));
        for (const PromoChoice& ch : promo_) {
            const QRectF r = square_rect(ch.sq);
            const bool hot = (ch.sq == promo_hover_);
            p.setPen(Qt::NoPen);
            p.setBrush(hot ? QColor("#f0f0f0") : QColor("#b8b8b8"));
            p.drawEllipse(r.center(), cell_ * 0.47, cell_ * 0.47);
            draw_piece(p, r.center(), cell_ * (hot ? 0.92 : 0.82), v_.side, ch.ptype, 1.0);
        }
    }
}
