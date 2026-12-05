// Capablanca AI — native Qt6 frontend.
//
// Board, MCTS and rules are the same ones the Python GUI uses: the rules come
// from the Rust engine through a C ABI, the search is a direct port of
// gui.py:SearchThread, and the network is the published .onnx graph.

#include <QApplication>
#include <QFileInfo>
#include <QSettings>
#include <QTimer>

#include "mainwindow.h"
#include "search.h"
#include "theme.h"

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    QApplication::setOrganizationName("Capablanca");
    QApplication::setApplicationName("CapablancaGUI");
    QApplication::setApplicationVersion("1.0");

    qRegisterMetaType<SearchResult>("SearchResult");

    app.setStyle("Fusion");
    app.setStyleSheet(theme::styleSheet());

    MainWindow window;
    window.show();

    const QStringList args = app.arguments();
    if (args.contains("--cpu")) window.set_device_by_name("cpu");
    if (args.contains("--npu")) window.set_device_by_name("npu");
    const int dev_arg = args.indexOf("--device");
    if (dev_arg >= 0 && dev_arg + 1 < args.size())
        window.set_device_by_name(args[dev_arg + 1].toLower());

    const int tab = args.indexOf("--tab");
    if (tab >= 0 && tab + 1 < args.size()) {
        const QString name = args[tab + 1].toLower();
        window.select_tab(name == "training" ? 1 : name == "settings" ? 2 : 0);
    }
    const int variant = args.indexOf("--variant");
    if (variant >= 0 && variant + 1 < args.size())
        window.set_variant(args[variant + 1].toLower() == "gothic" ? 1 : 0);
    const int mode = args.indexOf("--mode");
    if (mode >= 0 && mode + 1 < args.size()) {
        const QString m = args[mode + 1].toLower();
        window.set_mode(m == "white" ? 1 : m == "black" ? 2 : m == "selfplay" ? 3 : 0);
    }
    const int arch_arg = args.indexOf("--archive");
    if (arch_arg >= 0 && arch_arg + 1 < args.size())
        window.open_archive_cli(args[arch_arg + 1]);

    // Positional arguments (matching gui.py): [net.onnx|net.pth] [game.pgn|txt]
    for (int i = 1; i < args.size(); ++i) {
        const QString& a = args[i];
        if (a.startsWith("--")) {
            if (a != "--cpu" && a != "--npu" && a != "--analyze" && a != "--train-run" && a != "--download-net")
                ++i;  // skip flag value
            continue;
        }
        if (a.endsWith(".onnx", Qt::CaseInsensitive) || a.endsWith(".pth", Qt::CaseInsensitive)) {
            window.open_net_cli(a);
        } else if (QFileInfo::exists(a)) {
            window.open_pgn(a);
        }
    }

    if (args.contains("--analyze")) window.start_analysis();
    const int open = args.indexOf("--open");
    if (open >= 0 && open + 1 < args.size()) window.open_pgn(args[open + 1]);
    const int test_move = args.indexOf("--test-move");
    if (test_move >= 0 && test_move + 1 < args.size()) {
        const QString uci = args[test_move + 1];
        QTimer::singleShot(6000, &window, [&window, uci] { window.test_move(uci); });
    }
    const int rtab = args.indexOf("--rtab");
    if (rtab >= 0 && rtab + 1 < args.size()) {
        const QString n = args[rtab + 1].toLower();
        window.select_right_tab(n == "book" ? 1 : n == "archive" ? 2 : 0);
    }
    if (args.contains("--train-run")) window.start_training();
    if (args.contains("--download-net")) window.download_net_now();
    const int shot = args.indexOf("--shot");
    if (shot >= 0 && shot + 1 < args.size()) {
        const QString path = args[shot + 1];
        int delay = qEnvironmentVariableIntValue("CB_SHOT_DELAY");
        if (delay <= 0) delay = 1500;
        QTimer::singleShot(delay, &app, [&window, path] {
            window.grab().save(path);
            QCoreApplication::quit();
        });
    }
    return app.exec();
}
