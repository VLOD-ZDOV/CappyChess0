// Curated Capablanca & Gothic opening theory (54 FSF NNUE-verified lines).
// Mirrors the Android app's OpeningTheory.kt so desktop and mobile stay in sync.

#pragma once

#include <QString>
#include <QStringList>
#include <QVector>

enum class TheoryCategory {
    All = 0,
    Main,
    Sharp,
    Defense,
    Trap,
};

struct OpeningEntry {
    QString code;
    bool gothic = false;
    TheoryCategory category = TheoryCategory::Main;
    QString title;
    QString subtitle;
    QString eval_label;
    QStringList moves_uci;
    QString notation;
    int key_ply = 1;
    QString idea;
    QString tactics;
};

QString theory_category_label(TheoryCategory cat);
const QVector<OpeningEntry>& opening_theory_entries();

// Longest prefix match (at least 2 plies) for the active variant.
const OpeningEntry* detect_opening_theory(bool gothic, const QStringList& played_uci);
