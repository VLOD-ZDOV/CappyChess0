// Opening book explorer, archive browser tab, and archive picker dialog.
// All three read the self-play archive through ArchiveIndex.

#pragma once

#include <QAbstractTableModel>
#include <QDialog>
#include <QThread>
#include <QVector>
#include <QWidget>

#include <atomic>
#include <string>
#include <vector>

#include "archive.h"

class QComboBox;
class QLabel;
class QScrollArea;
class QSpinBox;
class QTableView;

class BookBox : public QWidget {
    Q_OBJECT
public:
    static constexpr int ROW_H = 46;
    static constexpr int HEAD_H = 26;

    explicit BookBox(QWidget* parent = nullptr);
    void set_state(const QString& state, const QString& status = {});
    void set_book_data(const BookEntry& entry, bool has_archive, int side, int ply, int max_ply);

signals:
    void move_activated(uint32_t move);

protected:
    void paintEvent(QPaintEvent*) override;
    void mouseMoveEvent(QMouseEvent*) override;
    void leaveEvent(QEvent*) override;
    void mousePressEvent(QMouseEvent*) override;

private:
    struct Item {
        uint32_t move = 0;
        int n = 0, w = 0, d = 0, l = 0;
        double w_pct = 0.0, d_pct = 0.0, l_pct = 0.0;
        double score = 0.5, freq = 0.0;
    };
    int row_at(int y) const;

    std::vector<Item> moves_data_;
    int total_games_ = 0;
    int side_to_move_ = 0;
    int hover_ = -1;
    QString state_ = "none";  // none | loading | ready
    QString status_;
    int ply_ = 0;
    int max_ply_ = 32;
};

class BookPanel : public QWidget {
    Q_OBJECT
public:
    explicit BookPanel(QWidget* parent = nullptr);
    void set_book_data(const BookEntry& entry, bool has_archive, int side, int ply, int max_ply);
    void set_loading(const QString& text);
    void set_status(const QString& text);

signals:
    void move_activated(uint32_t move);

private:
    QScrollArea* scroll_ = nullptr;
    BookBox* box_ = nullptr;
};

class ArchiveGamesModel : public QAbstractTableModel {
    Q_OBJECT
public:
    explicit ArchiveGamesModel(QObject* parent = nullptr);

    void set_rows(const ArchiveIndex* index, std::vector<int> ids);
    int game_id_at(int row) const;

    int rowCount(const QModelIndex& parent = QModelIndex()) const override;
    int columnCount(const QModelIndex& parent = QModelIndex()) const override;
    QVariant headerData(int section, Qt::Orientation orientation, int role = Qt::DisplayRole) const override;
    QVariant data(const QModelIndex& index, int role = Qt::DisplayRole) const override;
    void sort(int column, Qt::SortOrder order = Qt::AscendingOrder) override;

private:
    void apply_sort();

    const ArchiveIndex* index_ = nullptr;
    std::vector<int> ids_;
    int sort_col_ = 0;
    Qt::SortOrder sort_order_ = Qt::DescendingOrder;
};

class ArchivePanel : public QWidget {
    Q_OBJECT
public:
    explicit ArchivePanel(QWidget* parent = nullptr);
    void set_index(const ArchiveIndex* index);
    void refresh();
    void set_status(const QString& text);

signals:
    void game_chosen(int gid);

private:
    const ArchiveIndex* index_ = nullptr;
    ArchiveGamesModel* model_ = nullptr;
    QTableView* table_ = nullptr;
    QComboBox* filter_ = nullptr;
    QLabel* status_ = nullptr;
};

class ArchiveDialog : public QDialog {
    Q_OBJECT
public:
    explicit ArchiveDialog(QWidget* parent = nullptr);
    void update_archive_view(const ArchiveIndex* index, const QString& status = {});

signals:
    void directory_chosen(const QString& dir);
    void load_game(int gid);

private:
    void apply_filter();
    void load_selected();

    const ArchiveIndex* index_ = nullptr;
    ArchiveGamesModel* model_ = nullptr;
    QTableView* table_ = nullptr;
    QLabel* lbl_path_ = nullptr;
    QLabel* lbl_count_ = nullptr;
    QComboBox* cb_result_ = nullptr;
    QComboBox* cb_term_ = nullptr;
    QComboBox* cb_source_ = nullptr;
    QSpinBox* spin_min_plies_ = nullptr;
    QSpinBox* spin_max_plies_ = nullptr;
};

class ArchiveLoadThread : public QThread {
    Q_OBJECT
public:
    ArchiveLoadThread(QString dir, int max_book_ply, std::string start_fen,
                      QObject* parent = nullptr);
    ~ArchiveLoadThread() override;
    ArchiveIndex* index() { return &index_; }

signals:
    void progress(const QString& text);
    void meta_ready();
    void book_ready();
    void failed(const QString& text);

protected:
    void run() override;

private:
    ArchiveIndex index_;
    QString dir_;
    int max_book_ply_;
    std::string start_fen_;
    std::atomic<bool> cancel_{false};
};
