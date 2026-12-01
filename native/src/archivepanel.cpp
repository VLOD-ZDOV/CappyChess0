#include "archivepanel.h"

#include <QAbstractItemView>
#include <QBrush>
#include <QComboBox>
#include <QFileDialog>
#include <QFontDatabase>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QKeySequence>
#include <QLabel>
#include <QLocale>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPushButton>
#include <QScrollArea>
#include <QShortcut>
#include <QSpinBox>
#include <QTableView>
#include <QVBoxLayout>

#include <algorithm>

#include "engine.h"
#include "theme.h"

namespace {

const char* term_name(int term) {
    switch (term) {
        case 0: return "мат";
        case 1: return "сдача";
        case 2: return "ничья по правилам";
        case 3: return "лимит ходов";
        case 4: return "судья";
        case 5: return "пат";
        case 6: return "50 ходов";
        case 7: return "троекратное повторение";
        case 8: return "недостаток материала";
        default: return "?";
    }
}

const char* source_name(int src) {
    switch (src) {
        case 0: return "самоигра";
        case 1: return "матч сетей";
        case 2: return "против движка";
        case 3: return "человек";
        case 4: return "перебор дебюта";
        default: return "неизвестно";
    }
}

QFont ui_font(double pt, bool bold = false, bool mono = false) {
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

// ─────────────────────────────── BookBox ──────────────────────────────────

BookBox::BookBox(QWidget* parent) : QWidget(parent) {
    setMouseTracking(true);
    setMinimumWidth(300);
}

void BookBox::set_state(const QString& state, const QString& status) {
    state_ = state;
    status_ = status;
    if (state_ != "ready") {
        moves_data_.clear();
        total_games_ = 0;
        hover_ = -1;
        setMinimumHeight(ROW_H + HEAD_H + 4);
    }
    update();
}

void BookBox::set_book_data(const BookEntry& entry, bool has_archive, int side, int ply,
                            int max_ply) {
    if (has_archive) {
        state_ = "ready";
    } else if (state_ == "ready") {
        state_ = "none";
    }
    ply_ = ply;
    max_ply_ = max_ply;
    side_to_move_ = side;
    hover_ = -1;
    moves_data_.clear();
    total_games_ = entry.total;

    if (entry.total > 0 && !entry.moves.empty()) {
        moves_data_.reserve(entry.moves.size());
        for (const BookMove& bm : entry.moves) {
            Item it;
            it.move = bm.move;
            it.n = bm.n;
            it.w = bm.w;
            it.d = bm.d;
            it.l = bm.l;
            if (bm.n > 0) {
                it.w_pct = static_cast<double>(bm.w) / bm.n;
                it.d_pct = static_cast<double>(bm.d) / bm.n;
                it.l_pct = static_cast<double>(bm.l) / bm.n;
                it.score = (bm.w + 0.5 * bm.d) / bm.n;
            }
            it.freq = entry.total > 0 ? static_cast<double>(bm.n) / entry.total : 0.0;
            moves_data_.push_back(it);
        }
    }
    setMinimumHeight(std::max<int>(1, static_cast<int>(moves_data_.size())) * ROW_H + HEAD_H + 4);
    update();
}

int BookBox::row_at(int y) const {
    if (y < HEAD_H) return -1;
    const int i = (y - HEAD_H) / ROW_H;
    return (i >= 0 && i < static_cast<int>(moves_data_.size())) ? i : -1;
}

void BookBox::mouseMoveEvent(QMouseEvent* ev) {
    const int h = row_at(static_cast<int>(ev->position().y()));
    if (h != hover_) {
        hover_ = h;
        setCursor(h >= 0 ? Qt::PointingHandCursor : Qt::ArrowCursor);
        if (h >= 0) {
            const Item& d = moves_data_[static_cast<size_t>(h)];
            const QLocale loc = QLocale::c();
            setToolTip(QString("%1: %2 партий — +%3 =%4 −%5")
                           .arg(QString::fromStdString(move_uci(d.move)))
                           .arg(loc.toString(d.n))
                           .arg(loc.toString(d.w))
                           .arg(loc.toString(d.d))
                           .arg(loc.toString(d.l)));
        } else {
            setToolTip(QString());
        }
        update();
    }
}

void BookBox::leaveEvent(QEvent*) {
    if (hover_ >= 0) {
        hover_ = -1;
        setCursor(Qt::ArrowCursor);
        update();
    }
}

void BookBox::mousePressEvent(QMouseEvent* ev) {
    const int i = row_at(static_cast<int>(ev->position().y()));
    if (i >= 0 && ev->button() == Qt::LeftButton)
        emit move_activated(moves_data_[static_cast<size_t>(i)].move);
}

void BookBox::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.fillRect(rect(), QColor(theme::BG2));
    const int w = width();

    auto centered = [&](const QString& text) {
        p.setPen(QColor("#8a8a8a"));
        p.setFont(ui_font(10));
        p.drawText(rect().adjusted(16, 16, -16, -16), Qt::AlignCenter | Qt::TextWordWrap, text);
    };

    if (state_ == "loading") {
        centered(status_.isEmpty() ? QStringLiteral("Архив загружается…") : status_);
        return;
    }
    if (state_ != "ready") {
        centered(status_.isEmpty()
                     ? QStringLiteral("Архив не загружен.\nОткройте его кнопкой «Архив…».")
                     : status_);
        return;
    }
    if (moves_data_.empty()) {
        if (ply_ >= max_ply_) {
            centered(QString("Книга строится по первым %1 полуходам партий.").arg(max_ply_));
        } else {
            centered("В архиве нет партий с этой позицией.");
        }
        return;
    }

    const QLocale loc = QLocale::c();
    const QString who = (side_to_move_ == 0) ? "белые" : "чёрные";
    p.setPen(QColor("#aaaaaa"));
    p.setFont(ui_font(8, true));
    p.drawText(QRect(10, 4, w - 20, 18), Qt::AlignVCenter | Qt::AlignLeft,
               QString("Партий: %1   ·   ходят %2").arg(loc.toString(total_games_), who));
    p.drawText(QRect(10, 4, w - 20, 18), Qt::AlignVCenter | Qt::AlignRight, "очки");
    p.setPen(QPen(QColor(theme::BORDER), 1));
    p.drawLine(8, HEAD_H - 3, w - 8, HEAD_H - 3);

    const QFont f_move = ui_font(10.5, true, true);
    const QFont f_small = ui_font(8);
    const QFont f_score = ui_font(9, true);
    const QFont f_bar = ui_font(7.5, true);

    for (size_t i = 0; i < moves_data_.size(); ++i) {
        const Item& d = moves_data_[i];
        const int y = HEAD_H + static_cast<int>(i) * ROW_H;
        const QRect row(0, y, w, ROW_H);
        if (static_cast<int>(i) == hover_) {
            p.fillRect(row, QColor(theme::BG3));
        } else if (i % 2) {
            p.fillRect(row, QColor("#282828"));
        }

        p.setPen(QColor(theme::FG));
        p.setFont(f_move);
        p.drawText(QRect(12, y + 3, 90, 18), Qt::AlignVCenter | Qt::AlignLeft,
                   QString::fromStdString(move_uci(d.move)));

        p.setPen(QColor(theme::FG_DIM));
        p.setFont(f_small);
        p.drawText(QRect(100, y + 3, 150, 18), Qt::AlignVCenter | Qt::AlignLeft,
                   QString("%1 партий · %2%").arg(loc.toString(d.n)).arg(d.freq * 100.0, 0, 'f', 0));

        p.setPen(QColor(theme::ACCENT).lighter(125));
        p.setFont(f_score);
        p.drawText(QRect(w - 84, y + 3, 72, 18), Qt::AlignVCenter | Qt::AlignRight,
                   QString("%1%").arg(d.score * 100.0, 0, 'f', 1));

        const double bx = 12.0;
        const double bw = std::max(0.0, static_cast<double>(w - 24));
        const double by = y + 23.0;
        const double bh = 16.0;
        const double ww = bw * d.w_pct;
        const double dw = bw * d.d_pct;
        const double lw = std::max(0.0, bw - ww - dw);

        p.save();
        QPainterPath clip;
        clip.addRoundedRect(QRectF(bx, by, bw, bh), 3, 3);
        p.setClipPath(clip);
        p.setPen(Qt::NoPen);
        if (ww > 0) {
            p.setBrush(theme::W_COL);
            p.drawRect(QRectF(bx, by, ww, bh));
        }
        if (dw > 0) {
            p.setBrush(theme::D_COL);
            p.drawRect(QRectF(bx + ww, by, dw, bh));
        }
        if (lw > 0) {
            p.setBrush(theme::L_COL);
            p.drawRect(QRectF(bx + ww + dw, by, lw, bh));
        }
        p.restore();

        p.setFont(f_bar);
        p.setPen(QColor("#ffffff"));
        auto draw_pct = [&](double x, double width, double pct) {
            if (width >= 30.0)
                p.drawText(QRectF(x, by, width, bh), Qt::AlignCenter,
                           QString("%1%").arg(pct * 100.0, 0, 'f', 0));
        };
        draw_pct(bx, ww, d.w_pct);
        draw_pct(bx + ww, dw, d.d_pct);
        draw_pct(bx + ww + dw, lw, d.l_pct);
    }
}

BookPanel::BookPanel(QWidget* parent) : QWidget(parent) {
    auto* lay = new QVBoxLayout(this);
    lay->setContentsMargins(0, 0, 0, 0);
    lay->setSpacing(0);

    scroll_ = new QScrollArea(this);
    scroll_->setWidgetResizable(true);
    scroll_->setFrameShape(QFrame::NoFrame);
    scroll_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);

    box_ = new BookBox();
    scroll_->setWidget(box_);
    lay->addWidget(scroll_, 1);

    connect(box_, &BookBox::move_activated, this, &BookPanel::move_activated);
}

void BookPanel::set_book_data(const BookEntry& entry, bool has_archive, int side, int ply,
                              int max_ply) {
    box_->set_book_data(entry, has_archive, side, ply, max_ply);
}

void BookPanel::set_loading(const QString& text) { box_->set_state("loading", text); }
void BookPanel::set_status(const QString& text) { box_->set_state("none", text); }

// ────────────────────────── ArchiveGamesModel ─────────────────────────────

ArchiveGamesModel::ArchiveGamesModel(QObject* parent) : QAbstractTableModel(parent) {}

void ArchiveGamesModel::set_rows(const ArchiveIndex* index, std::vector<int> ids) {
    beginResetModel();
    index_ = index;
    ids_ = std::move(ids);
    apply_sort();
    endResetModel();
}

int ArchiveGamesModel::game_id_at(int row) const {
    return (row >= 0 && row < static_cast<int>(ids_.size())) ? ids_[static_cast<size_t>(row)] : -1;
}

int ArchiveGamesModel::rowCount(const QModelIndex& parent) const {
    return parent.isValid() ? 0 : static_cast<int>(ids_.size());
}

int ArchiveGamesModel::columnCount(const QModelIndex& parent) const {
    return parent.isValid() ? 0 : 6;
}

QVariant ArchiveGamesModel::headerData(int section, Qt::Orientation orientation, int role) const {
    if (orientation == Qt::Horizontal && role == Qt::DisplayRole) {
        static const char* kHeaders[] = {"№", "Итерация", "Исход", "Полуходов", "Окончание", "Источник"};
        if (section >= 0 && section < 6) return QString::fromUtf8(kHeaders[section]);
    }
    return {};
}

QVariant ArchiveGamesModel::data(const QModelIndex& idx, int role) const {
    if (!idx.isValid() || !index_) return {};
    const int row = idx.row();
    if (row < 0 || row >= static_cast<int>(ids_.size())) return {};
    const int gid = ids_[static_cast<size_t>(row)];
    const GameMeta& gm = index_->game(gid);
    const int col = idx.column();

    if (role == Qt::DisplayRole) {
        switch (col) {
            case 0: return QString::number(gid);
            case 1: return (gm.iter >= 0 && gm.iter < 100'000) ? QString::number(gm.iter) : "—";
            case 2: return gm.result > 0 ? "1-0" : (gm.result < 0 ? "0-1" : "½-½");
            case 3: return QString("%1  (ход %2)").arg(gm.plies).arg((gm.plies + 1) / 2);
            case 4: return QString::fromUtf8(term_name(gm.term));
            case 5: return QString::fromUtf8(source_name(gm.source));
            default: return {};
        }
    }
    if (role == Qt::ForegroundRole && col == 2) {
        if (gm.result > 0) return QBrush(QColor("#5cc275"));
        if (gm.result < 0) return QBrush(QColor("#e86a52"));
        return QBrush(QColor("#a8a8a8"));
    }
    if (role == Qt::TextAlignmentRole && col <= 3) {
        return static_cast<int>(Qt::AlignCenter);
    }
    return {};
}

void ArchiveGamesModel::sort(int column, Qt::SortOrder order) {
    emit layoutAboutToBeChanged();
    sort_col_ = column;
    sort_order_ = order;
    apply_sort();
    emit layoutChanged();
}

void ArchiveGamesModel::apply_sort() {
    if (!index_ || ids_.empty()) return;
    const bool desc = (sort_order_ == Qt::DescendingOrder);
    std::stable_sort(ids_.begin(), ids_.end(), [&](int a, int b) {
        const GameMeta& ga = index_->game(a);
        const GameMeta& gb = index_->game(b);
        auto key = [&](int gid, const GameMeta& g) -> int64_t {
            switch (sort_col_) {
                case 0: return gid;
                case 1: return g.iter;
                case 2: return g.result;
                case 3: return g.plies;
                case 4: return g.term;
                case 5: return g.source;
                default: return gid;
            }
        };
        const int64_t ka = key(a, ga);
        const int64_t kb = key(b, gb);
        return desc ? (ka > kb) : (ka < kb);
    });
}

// ───────────────────────────── ArchivePanel ───────────────────────────────

ArchivePanel::ArchivePanel(QWidget* parent) : QWidget(parent) {
    auto* lay = new QVBoxLayout(this);
    lay->setContentsMargins(6, 4, 6, 4);
    lay->setSpacing(4);

    auto* top = new QWidget();
    auto* top_lay = new QHBoxLayout(top);
    top_lay->setContentsMargins(0, 0, 0, 0);
    top_lay->addWidget(new QLabel("Исход"));
    filter_ = new QComboBox();
    filter_->addItems({"все", "1-0", "0-1", "½-½"});
    top_lay->addWidget(filter_);
    status_ = new QLabel("архив не загружен");
    status_->setStyleSheet(QString("color: %1;").arg(theme::FG_DIM));
    top_lay->addWidget(status_, 1);
    lay->addWidget(top);

    model_ = new ArchiveGamesModel(this);
    table_ = new QTableView();
    table_->setModel(model_);
    table_->verticalHeader()->setVisible(false);
    table_->verticalHeader()->setDefaultSectionSize(22);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::SingleSelection);
    table_->setAlternatingRowColors(true);
    table_->setSortingEnabled(true);
    table_->horizontalHeader()->setSortIndicator(0, Qt::DescendingOrder);
    table_->setFocusPolicy(Qt::NoFocus);
    table_->setShowGrid(false);
    auto* hh = table_->horizontalHeader();
    hh->resizeSection(0, 72);
    hh->resizeSection(1, 64);
    hh->resizeSection(2, 52);
    hh->resizeSection(3, 100);
    hh->setSectionResizeMode(4, QHeaderView::Stretch);
    hh->resizeSection(5, 105);
    lay->addWidget(table_, 1);

    connect(filter_, &QComboBox::currentIndexChanged, this, [this](int) { refresh(); });
    connect(table_, &QTableView::doubleClicked, this, [this](const QModelIndex& idx) {
        const int gid = model_->game_id_at(idx.row());
        if (gid >= 0) emit game_chosen(gid);
    });
}

void ArchivePanel::set_index(const ArchiveIndex* index) { index_ = index; }

void ArchivePanel::set_status(const QString& text) { status_->setText(text); }

void ArchivePanel::refresh() {
    if (!index_ || index_->game_count() == 0) {
        model_->set_rows(nullptr, {});
        set_status("архив не загружен");
        return;
    }
    const int mode = filter_->currentIndex();  // 0 all, 1 white, 2 black, 3 draws
    std::vector<int> ids;
    ids.reserve(static_cast<size_t>(index_->game_count()));
    for (int gid = 0; gid < index_->game_count(); ++gid) {
        const GameMeta& gm = index_->game(gid);
        if (!gm.ok || gm.source == 4) continue;
        if (mode == 1 && gm.result <= 0) continue;
        if (mode == 2 && gm.result >= 0) continue;
        if (mode == 3 && gm.result != 0) continue;
        ids.push_back(gid);
    }
    const size_t shown = ids.size();
    model_->set_rows(index_, std::move(ids));
    set_status(QString("%1 партий").arg(QLocale::c().toString(static_cast<qulonglong>(shown))));
}

// ───────────────────────────── ArchiveDialog ──────────────────────────────

ArchiveDialog::ArchiveDialog(QWidget* parent) : QDialog(parent) {
    setWindowTitle("Архив партий");
    resize(940, 640);

    auto* lay = new QVBoxLayout(this);
    lay->setSpacing(8);

    auto* top_row = new QHBoxLayout();
    auto* btn_browse = new QPushButton("Выбрать каталог архива…");
    top_row->addWidget(btn_browse);
    lbl_path_ = new QLabel("Архив не выбран");
    lbl_path_->setStyleSheet(QString("color: %1;").arg(theme::FG_DIM));
    lbl_path_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    top_row->addWidget(lbl_path_, 1);
    lay->addLayout(top_row);

    auto* filter_box = new QGroupBox("Фильтры");
    auto* fl = new QHBoxLayout(filter_box);
    fl->setSpacing(6);

    fl->addWidget(new QLabel("Исход"));
    cb_result_ = new QComboBox();
    cb_result_->addItems({"все", "1-0", "½-½", "0-1"});
    fl->addWidget(cb_result_);

    fl->addWidget(new QLabel("Окончание"));
    cb_term_ = new QComboBox();
    cb_term_->addItem("все", -1);
    for (int t = 0; t <= 8; ++t) cb_term_->addItem(QString::fromUtf8(term_name(t)), t);
    fl->addWidget(cb_term_);

    fl->addWidget(new QLabel("Источник"));
    cb_source_ = new QComboBox();
    cb_source_->addItem("все партии", -2);
    cb_source_->addItem("всё, с перебором дебюта", -1);
    for (int s = 0; s <= 4; ++s) cb_source_->addItem(QString::fromUtf8(source_name(s)), s);
    fl->addWidget(cb_source_);

    fl->addWidget(new QLabel("Полуходов"));
    spin_min_plies_ = new QSpinBox();
    spin_min_plies_->setRange(0, 2000);
    fl->addWidget(spin_min_plies_);
    fl->addWidget(new QLabel("–"));
    spin_max_plies_ = new QSpinBox();
    spin_max_plies_->setRange(0, 2000);
    spin_max_plies_->setSpecialValueText("∞");
    fl->addWidget(spin_max_plies_);
    fl->addStretch();
    lay->addWidget(filter_box);

    model_ = new ArchiveGamesModel(this);
    table_ = new QTableView();
    table_->setModel(model_);
    table_->verticalHeader()->setVisible(false);
    table_->verticalHeader()->setDefaultSectionSize(24);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::SingleSelection);
    table_->setAlternatingRowColors(true);
    table_->setSortingEnabled(true);
    table_->horizontalHeader()->setSortIndicator(0, Qt::DescendingOrder);
    auto* hh = table_->horizontalHeader();
    hh->resizeSection(0, 90);
    hh->resizeSection(1, 80);
    hh->resizeSection(2, 60);
    hh->resizeSection(3, 120);
    hh->setSectionResizeMode(4, QHeaderView::Stretch);
    hh->resizeSection(5, 150);
    lay->addWidget(table_, 1);

    auto* bottom = new QHBoxLayout();
    lbl_count_ = new QLabel("Партий: 0");
    lbl_count_->setStyleSheet(QString("color: %1;").arg(theme::FG_DIM));
    bottom->addWidget(lbl_count_);
    bottom->addStretch();
    auto* btn_load = new QPushButton("Открыть на доске");
    btn_load->setDefault(true);
    bottom->addWidget(btn_load);
    auto* btn_close = new QPushButton("Закрыть");
    bottom->addWidget(btn_close);
    lay->addLayout(bottom);

    connect(btn_browse, &QPushButton::clicked, this, [this] {
        const QString d = QFileDialog::getExistingDirectory(this, "Выбрать каталог архива");
        if (!d.isEmpty()) emit directory_chosen(d);
    });
    connect(cb_result_, &QComboBox::currentIndexChanged, this, [this] { apply_filter(); });
    connect(cb_term_, &QComboBox::currentIndexChanged, this, [this] { apply_filter(); });
    connect(cb_source_, &QComboBox::currentIndexChanged, this, [this] { apply_filter(); });
    connect(spin_min_plies_, &QSpinBox::valueChanged, this, [this] { apply_filter(); });
    connect(spin_max_plies_, &QSpinBox::valueChanged, this, [this] { apply_filter(); });
    connect(table_, &QTableView::doubleClicked, this, [this](const QModelIndex& idx) {
        const int gid = model_->game_id_at(idx.row());
        if (gid >= 0) {
            emit load_game(gid);
            accept();
        }
    });
    connect(btn_load, &QPushButton::clicked, this, &ArchiveDialog::load_selected);
    connect(btn_close, &QPushButton::clicked, this, &QDialog::reject);
    new QShortcut(QKeySequence(Qt::Key_Return), table_, [this] { load_selected(); });
    new QShortcut(QKeySequence(Qt::Key_Enter), table_, [this] { load_selected(); });
}

void ArchiveDialog::update_archive_view(const ArchiveIndex* index, const QString& status) {
    index_ = index;
    if (!index_) {
        lbl_path_->setText(status.isEmpty() ? QStringLiteral("Архив не выбран") : status);
        model_->set_rows(nullptr, {});
        lbl_count_->clear();
        return;
    }
    lbl_path_->setText(index_->directory());
    apply_filter();
}

void ArchiveDialog::apply_filter() {
    if (!index_) {
        model_->set_rows(nullptr, {});
        lbl_count_->clear();
        return;
    }
    const int res_mode = cb_result_->currentIndex();  // 0 all, 1 1-0, 2 1/2, 3 0-1
    const int term_val = cb_term_->currentData().toInt();
    const int src_val = cb_source_->currentData().toInt();
    const int min_p = spin_min_plies_->value();
    const int max_p = spin_max_plies_->value();

    std::vector<int> ids;
    ids.reserve(static_cast<size_t>(index_->game_count()));
    for (int gid = 0; gid < index_->game_count(); ++gid) {
        const GameMeta& gm = index_->game(gid);
        if (!gm.ok) continue;
        if (res_mode == 1 && gm.result <= 0) continue;
        if (res_mode == 2 && gm.result != 0) continue;
        if (res_mode == 3 && gm.result >= 0) continue;
        if (term_val >= 0 && gm.term != term_val) continue;
        if (src_val == -2 && gm.source == 4) continue;
        if (src_val >= 0 && gm.source != src_val) continue;
        if (min_p > 0 && gm.plies < min_p) continue;
        if (max_p > 0 && gm.plies > max_p) continue;
        ids.push_back(gid);
    }
    const size_t shown = ids.size();
    model_->set_rows(index_, std::move(ids));
    const QLocale loc = QLocale::c();
    lbl_count_->setText(QString("Отобрано %1 из %2 записей · двойной щелчок или Enter — открыть")
                            .arg(loc.toString(static_cast<qulonglong>(shown)))
                            .arg(loc.toString(index_->game_count())));
}

void ArchiveDialog::load_selected() {
    const auto rows = table_->selectionModel()->selectedRows();
    if (rows.isEmpty()) return;
    const int gid = model_->game_id_at(rows.first().row());
    if (gid >= 0) {
        emit load_game(gid);
        accept();
    }
}

// ────────────────────────── ArchiveLoadThread ─────────────────────────────

ArchiveLoadThread::ArchiveLoadThread(QString dir, int max_book_ply, std::string start_fen,
                                     QObject* parent)
    : QThread(parent), dir_(std::move(dir)), max_book_ply_(max_book_ply),
      start_fen_(std::move(start_fen)) {}

ArchiveLoadThread::~ArchiveLoadThread() {
    cancel_.store(true);
    wait(30000);
}

void ArchiveLoadThread::run() {
    const auto report = [this](const QString& t) { emit progress(t); };
    if (!index_.load_meta(dir_, &cancel_, report)) {
        if (!cancel_.load()) emit failed("Не удалось прочитать архив в " + dir_);
        return;
    }
    if (cancel_.load()) return;
    emit meta_ready();
    index_.build_book(max_book_ply_, start_fen_, &cancel_, report);
    if (cancel_.load()) return;
    emit book_ready();
}
