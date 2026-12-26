#include "theorypanel.h"

#include <QButtonGroup>
#include <QColor>
#include <QFontDatabase>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPushButton>
#include <QScrollArea>
#include <QSplitter>
#include <QVBoxLayout>

#include <algorithm>

#include "theme.h"

namespace {

QString category_color(TheoryCategory cat) {
    switch (cat) {
        case TheoryCategory::Trap: return QStringLiteral("#cf4f3a");
        case TheoryCategory::Sharp: return QStringLiteral("#e0932b");
        case TheoryCategory::Defense: return QStringLiteral("#3fb35f");
        case TheoryCategory::Main: return QStringLiteral("#5b9bd5");
        case TheoryCategory::All: return QStringLiteral("#5b9bd5");
    }
    return theme::ACCENT;
}

QString category_short_tag(TheoryCategory cat) {
    switch (cat) {
        case TheoryCategory::Main: return QStringLiteral("Главн.");
        case TheoryCategory::Sharp: return QStringLiteral("Атака");
        case TheoryCategory::Defense: return QStringLiteral("Защита");
        case TheoryCategory::Trap: return QStringLiteral("Ловушка");
        case TheoryCategory::All: return QStringLiteral("Все");
    }
    return {};
}

QString chip_style(const QString& accent) {
    return QStringLiteral(
               "QPushButton { background: %1; border: 1px solid #484848; border-radius: 4px; "
               "padding: 3px 6px; font-size: 11px; color: %2; }"
               "QPushButton:hover { background: #3f3f3f; border-color: %3; }"
               "QPushButton:checked { background: %3; border-color: %3; color: #ffffff; "
               "font-weight: bold; }")
        .arg(theme::BG3, theme::FG, accent);
}

QString pill_style(const QString& bg, const QString& fg = QStringLiteral("#ffffff")) {
    return QStringLiteral(
               "background: %1; color: %2; border-radius: 3px; padding: 1px 6px; "
               "font-size: 11px; font-weight: bold;")
        .arg(bg, fg);
}

}  // namespace

TheoryPanel::TheoryPanel(QWidget* parent) : QWidget(parent) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(6, 6, 6, 6);
    root->setSpacing(6);

    intro_label_ = new QLabel();
    intro_label_->setWordWrap(true);
    intro_label_->setStyleSheet(QString("color: %1; font-size: 11px;").arg(theme::FG_DIM));
    root->addWidget(intro_label_);

    detected_btn_ = new QPushButton();
    detected_btn_->setFocusPolicy(Qt::NoFocus);
    detected_btn_->setCursor(Qt::PointingHandCursor);
    detected_btn_->setVisible(false);
    detected_btn_->setStyleSheet(QStringLiteral(
        "QPushButton { background: #263a4d; border: 1px solid %1; border-radius: 4px; "
        "padding: 5px 8px; text-align: left; color: #e8f1fa; font-weight: bold; font-size: 11px; }"
        "QPushButton:hover { background: #2f4961; }")
                                     .arg(theme::ACCENT));
    connect(detected_btn_, &QPushButton::clicked, this, [this] {
        if (!detected_code_.isEmpty()) select_entry_by_code(detected_code_);
    });
    root->addWidget(detected_btn_);

    // Category filter buttons arranged in 2 compact rows so nothing clips at 330px width.
    cat_group_ = new QButtonGroup(this);
    cat_group_->setExclusive(true);
    constexpr TheoryCategory kCats[5] = {
        TheoryCategory::All,
        TheoryCategory::Main,
        TheoryCategory::Sharp,
        TheoryCategory::Defense,
        TheoryCategory::Trap,
    };
    auto* row1 = new QHBoxLayout();
    row1->setContentsMargins(0, 0, 0, 0);
    row1->setSpacing(4);
    auto* row2 = new QHBoxLayout();
    row2->setContentsMargins(0, 0, 0, 0);
    row2->setSpacing(4);

    for (int i = 0; i < 5; ++i) {
        auto* btn = new QPushButton();
        btn->setCheckable(true);
        btn->setFocusPolicy(Qt::NoFocus);
        btn->setStyleSheet(chip_style(category_color(kCats[i])));
        cat_btns_[i] = btn;
        cat_group_->addButton(btn, i);
        if (i < 3) {
            row1->addWidget(btn, 1);
        } else {
            row2->addWidget(btn, 1);
        }
    }
    cat_btns_[0]->setChecked(true);
    root->addLayout(row1);
    root->addLayout(row2);

    connect(cat_group_, &QButtonGroup::idClicked, this, [this](int id) {
        selected_cat_ = static_cast<TheoryCategory>(std::clamp(id, 0, 4));
        rebuild_list();
    });

    search_edit_ = new QLineEdit();
    search_edit_->setPlaceholderText("Поиск по названию, коду или ходам…");
    search_edit_->setClearButtonEnabled(true);
    connect(search_edit_, &QLineEdit::textChanged, this, [this] { rebuild_list(); });
    root->addWidget(search_edit_);

    auto* splitter = new QSplitter(Qt::Vertical);
    splitter->setChildrenCollapsible(false);

    list_ = new QListWidget();
    list_->setFocusPolicy(Qt::NoFocus);
    list_->setAlternatingRowColors(true);
    list_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    list_->setStyleSheet(QStringLiteral(
        "QListWidget { background: %1; alternate-background-color: #2f2f2f; "
        "border: 1px solid %2; border-radius: 4px; }"
        "QListWidget::item { padding: 4px 6px; }"
        "QListWidget::item:selected { background: #34587d; color: #ffffff; }")
                             .arg(theme::BG2, theme::BORDER));
    connect(list_, &QListWidget::currentRowChanged, this, [this](int row) {
        if (row < 0 || row >= list_->count()) {
            show_entry(-1);
            return;
        }
        show_entry(list_->item(row)->data(Qt::UserRole).toInt());
    });
    connect(list_, &QListWidget::itemDoubleClicked, this, [this](QListWidgetItem* item) {
        if (!item) return;
        const int idx = item->data(Qt::UserRole).toInt();
        const auto& entries = opening_theory_entries();
        if (idx >= 0 && idx < entries.size()) {
            const OpeningEntry& e = entries[idx];
            emit open_line_requested(e.moves_uci, e.moves_uci.size(),
                                     QString("%1 · %2").arg(e.code, e.title));
        }
    });
    splitter->addWidget(list_);

    auto* detail_scroll = new QScrollArea();
    detail_scroll->setWidgetResizable(true);
    detail_scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);

    detail_frame_ = new QFrame();
    detail_frame_->setStyleSheet(QStringLiteral(
        "QFrame { background: %1; border: 1px solid %2; border-radius: 4px; }"
        "QLabel { border: none; background: transparent; }")
                                     .arg(theme::BG, theme::BORDER));
    auto* dlay = new QVBoxLayout(detail_frame_);
    dlay->setContentsMargins(8, 8, 8, 8);
    dlay->setSpacing(6);

    auto* badges = new QHBoxLayout();
    badges->setContentsMargins(0, 0, 0, 0);
    badges->setSpacing(5);
    badge_code_ = new QLabel();
    badge_cat_ = new QLabel();
    badge_eval_ = new QLabel();
    badges->addWidget(badge_code_);
    badges->addWidget(badge_cat_);
    badges->addStretch();
    badges->addWidget(badge_eval_);
    dlay->addLayout(badges);

    title_lbl_ = new QLabel();
    title_lbl_->setWordWrap(true);
    title_lbl_->setStyleSheet("font-size: 13px; font-weight: bold; color: #f0f0f0;");
    dlay->addWidget(title_lbl_);

    subtitle_lbl_ = new QLabel();
    subtitle_lbl_->setWordWrap(true);
    subtitle_lbl_->setStyleSheet(QString("font-size: 11px; color: %1;").arg(theme::FG_DIM));
    dlay->addWidget(subtitle_lbl_);

    notation_lbl_ = new QLabel();
    notation_lbl_->setWordWrap(true);
    notation_lbl_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    QFont mono = QFontDatabase::systemFont(QFontDatabase::FixedFont);
    mono.setPointSize(9);
    notation_lbl_->setFont(mono);
    notation_lbl_->setStyleSheet(QStringLiteral(
        "background: %1; border: 1px solid %2; border-radius: 4px; padding: 5px 6px; "
        "color: #d8e6f3;")
                                     .arg(theme::BG2, theme::BORDER));
    dlay->addWidget(notation_lbl_);

    auto* idea_head = new QLabel("Идея и план");
    idea_head->setStyleSheet(
        QString("color: %1; font-weight: bold; font-size: 11px;").arg(theme::ACCENT));
    dlay->addWidget(idea_head);

    idea_lbl_ = new QLabel();
    idea_lbl_->setWordWrap(true);
    idea_lbl_->setStyleSheet("font-size: 12px; color: #dcdcdc;");
    dlay->addWidget(idea_lbl_);

    tactics_head_ = new QLabel("Ключевая тактика");
    tactics_head_->setStyleSheet("color: #e0932b; font-weight: bold; font-size: 11px;");
    dlay->addWidget(tactics_head_);

    tactics_lbl_ = new QLabel();
    tactics_lbl_->setWordWrap(true);
    tactics_lbl_->setStyleSheet("font-size: 12px; color: #dcdcdc;");
    dlay->addWidget(tactics_lbl_);
    dlay->addStretch();

    detail_scroll->setWidget(detail_frame_);
    splitter->addWidget(detail_scroll);
    splitter->setStretchFactor(0, 1);
    splitter->setStretchFactor(1, 2);
    splitter->setSizes({145, 295});
    root->addWidget(splitter, 1);

    auto* btn_row = new QHBoxLayout();
    btn_row->setContentsMargins(0, 2, 0, 0);
    btn_row->setSpacing(6);
    btn_open_full_ = new QPushButton("Открыть полностью");
    btn_open_full_->setObjectName("primary");
    btn_open_full_->setFocusPolicy(Qt::NoFocus);
    btn_open_key_ = new QPushButton("Ключевой ход");
    btn_open_key_->setFocusPolicy(Qt::NoFocus);
    btn_row->addWidget(btn_open_full_, 1);
    btn_row->addWidget(btn_open_key_, 1);
    root->addLayout(btn_row);

    connect(btn_open_full_, &QPushButton::clicked, this, [this] {
        const auto& entries = opening_theory_entries();
        if (current_entry_index_ >= 0 && current_entry_index_ < entries.size()) {
            const OpeningEntry& e = entries[current_entry_index_];
            emit open_line_requested(e.moves_uci, e.moves_uci.size(),
                                     QString("%1 · %2").arg(e.code, e.title));
        }
    });
    connect(btn_open_key_, &QPushButton::clicked, this, [this] {
        const auto& entries = opening_theory_entries();
        if (current_entry_index_ >= 0 && current_entry_index_ < entries.size()) {
            const OpeningEntry& e = entries[current_entry_index_];
            const int ply = std::clamp(e.key_ply, 1, static_cast<int>(e.moves_uci.size()));
            emit open_line_requested(e.moves_uci, ply,
                                     QString("%1 · %2").arg(e.code, e.title));
        }
    });

    set_variant(false);
}

void TheoryPanel::set_variant(bool gothic) {
    gothic_ = gothic;
    if (gothic_) {
        intro_label_->setText(
            "Готика (16 линий): все пешки защищены, канцлер e1 и архиепископ g1 в центре — "
            "борьба за линию g. Проверено FSF NNUE.");
    } else {
        intro_label_->setText(
            "Капабланка 10×8 (38 линий): пешки i7/i2 без защиты со старта. "
            "Проверено FSF NNUE (глубина 18–19).");
    }
    detected_code_.clear();
    detected_btn_->setVisible(false);
    rebuild_counts();
    rebuild_list();
}

void TheoryPanel::set_played_moves(const QStringList& played_uci) {
    const OpeningEntry* match = detect_opening_theory(gothic_, played_uci);
    if (!match) {
        detected_code_.clear();
        detected_btn_->setVisible(false);
        return;
    }
    detected_code_ = match->code;
    detected_btn_->setText(
        QString("Дебют на доске: %1 · %2 (%3)")
            .arg(match->code, match->title, match->eval_label));
    detected_btn_->setToolTip("Нажмите, чтобы открыть описание и тактику этого дебюта");
    detected_btn_->setVisible(true);
}

void TheoryPanel::rebuild_counts() {
    int counts[5] = {0, 0, 0, 0, 0};
    for (const OpeningEntry& e : opening_theory_entries()) {
        if (e.gothic != gothic_) continue;
        counts[0]++;
        const int ci = static_cast<int>(e.category);
        if (ci >= 1 && ci <= 4) counts[ci]++;
    }
    constexpr TheoryCategory kCats[5] = {
        TheoryCategory::All,
        TheoryCategory::Main,
        TheoryCategory::Sharp,
        TheoryCategory::Defense,
        TheoryCategory::Trap,
    };
    for (int i = 0; i < 5; ++i) {
        cat_btns_[i]->setText(
            QString("%1 (%2)").arg(theory_category_label(kCats[i])).arg(counts[i]));
    }
}

void TheoryPanel::rebuild_list() {
    const QString prev_code = (current_entry_index_ >= 0 &&
                               current_entry_index_ < opening_theory_entries().size())
                                  ? opening_theory_entries()[current_entry_index_].code
                                  : QString();
    const QString query = search_edit_->text().trimmed();

    list_->blockSignals(true);
    list_->clear();

    int restore_row = -1;
    const auto& entries = opening_theory_entries();
    for (int i = 0; i < entries.size(); ++i) {
        const OpeningEntry& e = entries[i];
        if (e.gothic != gothic_) continue;
        if (selected_cat_ != TheoryCategory::All && e.category != selected_cat_) continue;
        if (!query.isEmpty()) {
            const bool hit = e.code.contains(query, Qt::CaseInsensitive) ||
                             e.title.contains(query, Qt::CaseInsensitive) ||
                             e.subtitle.contains(query, Qt::CaseInsensitive) ||
                             e.notation.contains(query, Qt::CaseInsensitive);
            if (!hit) continue;
        }
        const QString label = QString("%1 · %2   [%3]")
                                  .arg(e.code, e.title, e.eval_label);
        auto* item = new QListWidgetItem(label);
        item->setData(Qt::UserRole, i);
        item->setForeground(QColor(e.category == TheoryCategory::Trap ? "#f29c8e" : theme::FG));
        item->setToolTip(
            QString("%1 (%2)\n%3").arg(e.title, category_short_tag(e.category), e.notation));
        list_->addItem(item);
        if (e.code == prev_code) restore_row = list_->count() - 1;
    }

    list_->blockSignals(false);
    if (list_->count() > 0) {
        const int target_row = restore_row >= 0 ? restore_row : 0;
        list_->setCurrentRow(target_row);
        show_entry(list_->item(target_row)->data(Qt::UserRole).toInt());
    } else {
        show_entry(-1);
    }
}

void TheoryPanel::select_entry_by_code(const QString& code) {
    // Ensure visible even if currently filtered out.
    if (selected_cat_ != TheoryCategory::All) {
        selected_cat_ = TheoryCategory::All;
        cat_btns_[0]->setChecked(true);
    }
    if (!search_edit_->text().isEmpty()) {
        search_edit_->clear();
    }
    rebuild_list();
    const auto& entries = opening_theory_entries();
    for (int row = 0; row < list_->count(); ++row) {
        const int idx = list_->item(row)->data(Qt::UserRole).toInt();
        if (idx >= 0 && idx < entries.size() && entries[idx].code == code) {
            list_->setCurrentRow(row);
            list_->scrollToItem(list_->item(row));
            show_entry(idx);
            break;
        }
    }
}

void TheoryPanel::show_entry(int entry_index) {
    current_entry_index_ = entry_index;
    const auto& entries = opening_theory_entries();
    if (entry_index < 0 || entry_index >= entries.size()) {
        detail_frame_->setVisible(false);
        btn_open_full_->setEnabled(false);
        btn_open_key_->setEnabled(false);
        return;
    }
    const OpeningEntry& e = entries[entry_index];
    detail_frame_->setVisible(true);
    btn_open_full_->setEnabled(true);
    btn_open_key_->setEnabled(true);

    const QString accent = category_color(e.category);
    badge_code_->setText(e.code);
    badge_code_->setStyleSheet(pill_style("#3a3a3a", "#e6e6e6"));

    badge_cat_->setText(theory_category_label(e.category));
    badge_cat_->setStyleSheet(pill_style(accent));

    badge_eval_->setText(e.eval_label);
    badge_eval_->setStyleSheet(pill_style("#2d3c4a", "#dcebf7"));

    title_lbl_->setText(e.title);
    subtitle_lbl_->setText(e.subtitle);
    notation_lbl_->setText(e.notation);
    idea_lbl_->setText(e.idea);

    const bool is_trap = (e.category == TheoryCategory::Trap);
    tactics_head_->setText(is_trap ? "Опровержение / Ловушка" : "Ключевая тактика");
    tactics_head_->setStyleSheet(
        QString("color: %1; font-weight: bold; font-size: 11px;").arg(accent));
    tactics_lbl_->setText(e.tactics);

    const int ply = std::clamp(e.key_ply, 1, static_cast<int>(e.moves_uci.size()));
    const int move_no = (ply + 1) / 2;
    const QString side_dots = (ply % 2 == 1) ? "." : "…";
    btn_open_key_->setText(QString("Ключевой ход (%1%2)").arg(move_no).arg(side_dots));
}
