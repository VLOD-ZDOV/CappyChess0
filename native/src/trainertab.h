// Training dashboard: builds the train.py command line, runs it as a child
// process, and turns its log into a live picture of the run.
//
// The GUI stays free of PyTorch: training needs its own environment, and the
// tab only talks to it through the process boundary.

#pragma once

#include <QVector>
#include <QWidget>

class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QProcess;
class QPushButton;
class QSpinBox;

class LossChart : public QWidget {
    Q_OBJECT
public:
    explicit LossChart(QWidget* parent = nullptr);
    void add_point(double loss);
    void clear();
    void set_caption(const QString& text);

protected:
    void paintEvent(QPaintEvent*) override;

private:
    QVector<double> pts_;
    QString caption_ = "потерь пока нет";
};

class TrainerTab : public QWidget {
    Q_OBJECT
public:
    explicit TrainerTab(QWidget* parent = nullptr);
    ~TrainerTab() override;

    // Starts without a click; used by the headless smoke run.
    void start_now() { start(); }

    // Writes the last used settings so the next session does not start empty.
    void load_settings();
    void save_settings();

    QString python_path() const;
    QString train_dir() const;

private:
    QString build_command(QString* error) const;
    void start();
    void stop();
    void on_output();
    void on_finished(int code);
    void append_log(const QString& text);
    QString guess_python() const;

    QLineEdit* python_edit_ = nullptr;
    QLineEdit* dir_edit_ = nullptr;
    QLineEdit* ckpt_edit_ = nullptr;
    QComboBox* preset_ = nullptr;
    QSpinBox* iters_ = nullptr;
    QSpinBox* games_ = nullptr;
    QSpinBox* sims_ = nullptr;
    QSpinBox* train_steps_ = nullptr;
    QDoubleSpinBox* lr_ = nullptr;
    QSpinBox* save_every_ = nullptr;
    QLineEdit* extra_ = nullptr;
    QPushButton* start_btn_ = nullptr;
    QPushButton* stop_btn_ = nullptr;
    QLabel* state_ = nullptr;
    QPlainTextEdit* log_ = nullptr;
    LossChart* chart_ = nullptr;
    QProcess* proc_ = nullptr;
    QString buffer_;
};
