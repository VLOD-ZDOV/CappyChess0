// Design tokens of the Nibbler-style dark theme, kept in one place so the
// panels cannot drift apart.

#pragma once

#include <QColor>
#include <QString>

namespace theme {

inline const QString BG     = QStringLiteral("#232323");
inline const QString BG2    = QStringLiteral("#2b2b2b");
inline const QString BG3    = QStringLiteral("#353535");
inline const QString BORDER = QStringLiteral("#3f3f3f");
inline const QString FG     = QStringLiteral("#dcdcdc");
inline const QString FG_DIM = QStringLiteral("#9a9a9a");
inline const QString ACCENT = QStringLiteral("#5b9bd5");

inline const QColor LIGHT_SQ(0xee, 0xee, 0xd2);
inline const QColor DARK_SQ(0x76, 0x96, 0x56);
inline const QColor HL_LAST(246, 222, 90, 110);
inline const QColor HL_SEL(255, 236, 110, 150);
inline const QColor W_COL(QStringLiteral("#3aa655"));
inline const QColor D_COL(QStringLiteral("#7f8c8d"));
inline const QColor L_COL(QStringLiteral("#cf4f3a"));

// Rank palette for arrows: the network's first choice is green, then blue,
// orange, violet and teal — the same order the Python GUI uses.
inline const QColor RANK_COLORS[5] = {
    QColor(QStringLiteral("#3fb35f")), QColor(QStringLiteral("#4a8fe0")),
    QColor(QStringLiteral("#e0932b")), QColor(QStringLiteral("#a66bd0")),
    QColor(QStringLiteral("#26b0b0"))};

inline QString styleSheet() {
    return QStringLiteral(R"(
QMainWindow, QWidget { background: %1; color: %5; font-size: 12px; }
QToolTip { background: #111111; color: %5; border: 1px solid %4; padding: 4px; }
QFrame#toolbar { background: %2; border: 1px solid %4; border-radius: 6px; }
QFrame#toolbar QLabel { background: transparent; color: #b8b8b8; }
QFrame#vline { border: 0; border-left: 1px solid %4; margin: 3px 4px; background: transparent; }
QLabel#sectionTitle { color: %7; font-weight: bold; padding: 2px 2px 0 2px; }
QGroupBox { border: 1px solid %4; border-radius: 5px; margin-top: 9px; padding-top: 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: %7; font-weight: bold; }
QPushButton { background: %3; border: 1px solid #484848; border-radius: 4px; padding: 5px 10px; }
QPushButton:hover { background: #404040; border-color: %7; }
QPushButton:pressed { background: #4a4a4a; }
QPushButton:checked { background: #34587d; border-color: %7; color: #ffffff; }
QPushButton:disabled { background: #2b2b2b; border-color: #3a3a3a; color: #727272; }
QPushButton#primary { background: #2f4b66; border-color: #41698f; font-weight: bold; color: #ffffff; }
QPushButton#primary:hover { background: #36587a; }
QPushButton#primary:checked { background: #7a3b30; border-color: #a0503f; color: #ffffff; }
QPushButton#primary:disabled { background: #283440; border-color: #344454; color: #7a8b9c; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit {
    background: %1; border: 1px solid #474747; border-radius: 4px; padding: 3px 6px; }
QSpinBox, QComboBox { min-width: 60px; }
QSpinBox:focus, QComboBox:focus, QLineEdit:focus { border-color: %7; }
QComboBox QAbstractItemView { background: %2; border: 1px solid %4; selection-background-color: %7; }
QCheckBox { background: transparent; spacing: 6px; }
QTableWidget, QTableView {
    background: %2; alternate-background-color: #2f2f2f;
    border: 1px solid %4; border-radius: 4px; gridline-color: #363636; }
QTableWidget::item, QTableView::item { padding: 1px 4px; }
QTableWidget::item:selected, QTableView::item:selected { background: #34587d; color: #ffffff; }
QHeaderView::section { background: %3; color: #b0b0b0; border: 0; border-right: 1px solid %4; padding: 4px; }
QTabWidget::pane { border: 1px solid %4; background: %2; border-radius: 4px; top: -1px; }
QTabBar::tab {
    background: %3; color: %6; padding: 6px 16px;
    border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 2px; }
QTabBar::tab:hover:!selected { background: #3d3d3d; }
QTabBar::tab:selected { background: %2; color: %5; font-weight: bold; border-top: 2px solid %7; }
QScrollArea { border: 0; background: %2; }
QScrollBar:vertical { background: %2; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #4a4a4a; border-radius: 4px; min-height: 24px; margin: 2px; }
QScrollBar::handle:vertical:hover { background: #5a5a5a; }
QScrollBar:horizontal { background: %2; height: 10px; margin: 0; }
QScrollBar::handle:horizontal { background: #4a4a4a; border-radius: 4px; min-width: 24px; margin: 2px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: none; }
QSplitter::handle { background: %1; }
QSplitter::handle:hover { background: #3a3a3a; }
QStatusBar { background: %2; color: #b0b0b0; border-top: 1px solid %4; }
QStatusBar QLabel { background: transparent; }
QDialog { background: %1; }
)").arg(BG, BG2, BG3, BORDER, FG, FG_DIM, ACCENT);
}

}  // namespace theme
