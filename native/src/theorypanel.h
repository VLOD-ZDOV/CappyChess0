// Opening theory browser tab (Capablanca & Gothic, 54 FSF NNUE-verified lines).
// Supports category filtering, search, live detection of the current board line,
// and loading either the full line or jumping straight to its key tactical ply.

#pragma once

#include <QStringList>
#include <QWidget>

#include "openingtheory.h"

class QButtonGroup;
class QFrame;
class QLabel;
class QLineEdit;
class QListWidget;
class QPushButton;

class TheoryPanel : public QWidget {
    Q_OBJECT
public:
    explicit TheoryPanel(QWidget* parent = nullptr);

    void set_variant(bool gothic);
    void set_played_moves(const QStringList& played_uci);

signals:
    void open_line_requested(const QStringList& moves_uci, int seek_ply, const QString& title);

private:
    void rebuild_counts();
    void rebuild_list();
    void show_entry(int entry_index);
    void select_entry_by_code(const QString& code);

    bool gothic_ = false;
    TheoryCategory selected_cat_ = TheoryCategory::All;
    int current_entry_index_ = -1;
    QString detected_code_;

    QLabel* intro_label_ = nullptr;
    QPushButton* detected_btn_ = nullptr;
    QButtonGroup* cat_group_ = nullptr;
    QPushButton* cat_btns_[5] = {};
    QLineEdit* search_edit_ = nullptr;
    QListWidget* list_ = nullptr;

    QFrame* detail_frame_ = nullptr;
    QLabel* badge_code_ = nullptr;
    QLabel* badge_cat_ = nullptr;
    QLabel* badge_eval_ = nullptr;
    QLabel* title_lbl_ = nullptr;
    QLabel* subtitle_lbl_ = nullptr;
    QLabel* notation_lbl_ = nullptr;
    QLabel* idea_lbl_ = nullptr;
    QLabel* tactics_head_ = nullptr;
    QLabel* tactics_lbl_ = nullptr;
    QPushButton* btn_open_full_ = nullptr;
    QPushButton* btn_open_key_ = nullptr;
};
