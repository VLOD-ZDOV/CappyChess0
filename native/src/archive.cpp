#include "archive.h"

#include <QDir>
#include <cstdio>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <unordered_map>

#include "engine.h"

namespace {

constexpr uint32_t kNoMove = 0xFFFFFFFFu;

inline uint16_t le16(const char* p) {
    return uint16_t(uint8_t(p[0]) | (uint8_t(p[1]) << 8));
}
inline uint32_t le32(const char* p) {
    return uint32_t(uint8_t(p[0])) | (uint32_t(uint8_t(p[1])) << 8) |
           (uint32_t(uint8_t(p[2])) << 16) | (uint32_t(uint8_t(p[3])) << 24);
}
inline uint64_t le64(const char* p) {
    return uint64_t(le32(p)) | (uint64_t(le32(p + 4)) << 32);
}

int element_size(const std::string& descr) {
    if (descr.size() < 2) return 0;
    switch (descr[1]) {
        case 'i':
        case 'u':
        case 'f':
            break;
        default:
            return 0;
    }
    return std::atoi(descr.c_str() + 2);
}

}  // namespace

long long NpyArray::count() const {
    long long n = 1;
    if (shape.empty()) return 0;
    for (long long d : shape) n *= d;
    return n;
}

int NpyArray::elem_size() const { return element_size(descr); }

int64_t NpyArray::i64(long long i) const {
    const char* p = bytes.data() + i * elem_size();
    const int size = elem_size();
    if (size == 1) return int8_t(uint8_t(*p));
    if (size == 2) return int16_t(le16(p));
    if (size == 4) return int32_t(le32(p));
    if (size == 8) return int64_t(le64(p));
    return 0;
}

double NpyArray::f64(long long i) const {
    const int size = elem_size();
    const char* p = bytes.data() + i * size;
    if (size == 2) {
        // float16 -> float32
        uint16_t h = le16(p);
        uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, mant = h & 0x3ff;
        float out;
        if (exp == 0) {
            out = mant == 0 ? 0.0f : std::ldexp(float(mant), -24);
        } else if (exp == 31) {
            out = mant == 0 ? INFINITY : NAN;
        } else {
            out = std::ldexp(float(1024 + mant), int(exp) - 25);
        }
        return sign ? -out : out;
    }
    if (size == 4) {
        float f;
        std::memcpy(&f, p, 4);
        return f;
    }
    if (size == 8) {
        double d;
        std::memcpy(&d, p, 8);
        return d;
    }
    return 0.0;
}

bool NpzFile::open(const QString& path, QString* error) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        if (error) *error = "не открыть " + path;
        return false;
    }
    raw_.resize(static_cast<size_t>(f.size()));
    if (f.read(raw_.data(), f.size()) != f.size()) {
        if (error) *error = "короткое чтение " + path;
        return false;
    }
    fprintf(stderr, "[npz] %s size=%zu first=%02x%02x%02x%02x\n", qPrintable(path),
            raw_.size(), uint8_t(raw_[0]), uint8_t(raw_[1]), uint8_t(raw_[2]),
            uint8_t(raw_[3]));
    size_t pos = 0;
    while (pos + 30 <= raw_.size()) {
        const char* p = raw_.data() + pos;
        if (le32(p) != 0x04034b50u) break;  // central directory or end
        const uint16_t flags = le16(p + 6);
        const uint16_t method = le16(p + 8);
        const uint16_t name_len = le16(p + 26);
        const uint16_t extra_len = le16(p + 28);
        if (method != 0) break;  // the archive is written uncompressed
        // numpy streams the zip, so the sizes in the local header are 0xFFFFFFFF
        // placeholders and the real ones live in a ZIP64 extra field.
        uint64_t data_size = le32(p + 22);
        if (data_size == 0xFFFFFFFFull) {
            const char* ex = p + 30 + name_len;
            size_t left = extra_len;
            while (left >= 4) {
                const uint16_t id = le16(ex);
                const uint16_t sz = le16(ex + 2);
                if (id == 0x0001 && sz >= 8) {
                    data_size = le64(ex + 4);
                    break;
                }
                ex += 4 + sz;
                left -= 4 + sz;
            }
        }
        const size_t data_off = pos + 30 + name_len + extra_len;
        if (data_off + data_size > raw_.size()) break;
        std::string name(p + 30, name_len);
        if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0)
            name.resize(name.size() - 4);
        entries_[name] = Entry{data_off, static_cast<size_t>(data_size)};
        pos = data_off + static_cast<size_t>(data_size);
        (void)flags;
    }
    if (entries_.empty()) {
        if (error) *error = "в " + path + " не найдено массивов";
        return false;
    }
    return true;
}

bool NpzFile::read(const std::string& name, NpyArray* out, QString* error) const {
    auto it = entries_.find(name);
    if (it == entries_.end()) {
        if (error) *error = QString("в npz нет поля %1").arg(QString::fromStdString(name));
        return false;
    }
    const char* base = raw_.data() + it->second.offset;
    const size_t size = it->second.size;
    if (size < 10 || uint8_t(base[0]) != 0x93 || std::memcmp(base + 1, "NUMPY", 5) != 0) {
        if (error) *error = "повреждён заголовок npy";
        return false;
    }
    const uint16_t header_len = le16(base + 8);
    if (10u + header_len > size) {
        if (error) *error = "заголовок npy длиннее записи";
        return false;
    }
    const std::string header(base + 10, header_len);

    auto quoted = [&](const char* key) {
        const size_t at = header.find(key);
        if (at == std::string::npos) return std::string();
        const size_t after = at + std::strlen(key);
        const size_t q1 = header.find('\'', after);
        const size_t q2 = header.find('\'', q1 + 1);
        if (q1 == std::string::npos || q2 == std::string::npos) return std::string();
        return header.substr(q1 + 1, q2 - q1 - 1);
    };
    out->descr = quoted("'descr'");
    if (out->descr.empty()) out->descr = quoted("\"descr\"");

    // shape: (a, b)
    out->shape.clear();
    const size_t sh = header.find("'shape'");
    if (sh != std::string::npos) {
        const size_t open = header.find('(', sh);
        const size_t close = header.find(')', open);
        if (open != std::string::npos && close != std::string::npos) {
            const std::string nums = header.substr(open + 1, close - open - 1);
            long long v = -1;
            for (char c : nums) {
                if (c >= '0' && c <= '9') {
                    v = (v < 0 ? 0 : v * 10) + (c - '0');
                } else if (c == ',') {
                    if (v >= 0) out->shape.push_back(v);
                    v = -1;
                }
            }
            if (v >= 0) out->shape.push_back(v);
        }
    }
    const long long n = out->count();
    const int es = out->elem_size();
    if (es <= 0) {
        if (error) *error = "неизвестный тип " + QString::fromStdString(out->descr);
        return false;
    }
    const size_t data_off = 10 + header_len;
    if (data_off + size_t(n) * es > size) {
        if (error) *error = "данные npy короче заявленного размера";
        return false;
    }
    out->bytes.assign(base + data_off, base + data_off + n * es);
    return true;
}

// ─────────────────────────────── Archive index ────────────────────────────

bool ArchiveIndex::load_meta(const QString& dir, std::atomic<bool>* cancel,
                             const std::function<void(const QString&)>& progress) {
    dir_ = dir;
    QElapsedTimer timer;
    timer.start();

    QDir d(dir);
    const QStringList files = d.entryList({"meta_*.npz"}, QDir::Files, QDir::Name);
    fprintf(stderr, "[archive] dir=%s files=%lld exists=%d\n", qPrintable(dir), (long long)files.size(), (int)d.exists());
    if (files.isEmpty()) return false;

    size_t total_positions = 0;
    for (const QString& name : files) {
        QFileInfo fi(d.filePath(name));
        total_positions += static_cast<size_t>(fi.size());  // rough, for reserve only
    }
    (void)total_positions;

    games_.clear();
    moves_.clear();
    int done = 0;
    for (const QString& name : files) {
        if (cancel && cancel->load()) return false;
        NpzFile npz;
        QString err;
        if (!npz.open(d.filePath(name), &err)) {
            fprintf(stderr, "[archive] open fail %s: %s\n", qPrintable(name), qPrintable(err));
            progress(QString("Архив: пропускаю %1 (%2)").arg(name, err));
            continue;
        }
        NpyArray game, ply, side, move_raw, move_idx, g_result, g_plies, g_term, g_source,
            g_iter;
        const bool core = npz.read("game", &game, &err) && npz.read("ply", &ply, &err) &&
                          npz.read("side", &side, &err) && npz.read("g_result", &g_result, &err);
        if (!core) {
            fprintf(stderr, "[archive] core fields fail %s: %s\n", qPrintable(name),
                    qPrintable(err));
            progress(QString("Архив: в %1 нет обязательных полей").arg(name));
            continue;
        }
        npz.read("move_raw", &move_raw, &err);
        npz.read("move", &move_idx, &err);
        npz.read("g_plies", &g_plies, &err);
        npz.read("g_term", &g_term, &err);
        npz.read("g_source", &g_source, &err);
        npz.read("g_iter", &g_iter, &err);

        const long long n_games = g_result.count();
        const long long n_pos = game.count();
        const int first_game = static_cast<int>(games_.size());
        const int32_t chunk_base = static_cast<int32_t>(moves_.size());
        for (long long i = 0; i < n_games; ++i) {
            GameMeta gm;
            gm.result = static_cast<int8_t>(g_result.i64(i));
            gm.plies = g_plies.count() == n_games ? static_cast<int16_t>(g_plies.i64(i)) : 0;
            gm.term = g_term.count() == n_games ? static_cast<int8_t>(g_term.i64(i)) : 0;
            gm.source = g_source.count() == n_games ? static_cast<int8_t>(g_source.i64(i)) : 0;
            gm.iter = g_iter.count() == n_games ? static_cast<int32_t>(g_iter.i64(i)) : 0;
            gm.start = chunk_base;   // rewritten below once the counts are known
            gm.stored_plies = 0;
            games_.push_back(gm);
        }

        // Rows are written game by game; sort within the chunk if that ever breaks.
        std::vector<int> order;
        bool sorted = true;
        int64_t prev_game = -1, prev_ply = -1;
        for (long long i = 0; i < n_pos; ++i) {
            const int64_t g = game.i64(i), p = ply.i64(i);
            if (g < prev_game || (g == prev_game && p < prev_ply)) {
                sorted = false;
                break;
            }
            prev_game = g;
            prev_ply = p;
        }
        if (!sorted) {
            order.resize(n_pos);
            for (long long i = 0; i < n_pos; ++i) order[i] = static_cast<int>(i);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                const int64_t ga = game.i64(a), gb = game.i64(b);
                if (ga != gb) return ga < gb;
                return ply.i64(a) < ply.i64(b);
            });
        }

        const bool has_raw = move_raw.count() == n_pos;
        const bool has_idx = move_idx.count() == n_pos;
        std::vector<int16_t> first_ply(static_cast<size_t>(n_games), -1);
        const auto at = [&](long long i) { return sorted ? i : order[i]; };
        for (long long i = 0; i < n_pos; ++i) {
            const long long r = at(i);
            const int64_t gid = game.i64(r);
            if (gid < 0 || gid >= n_games) continue;
            GameMeta& gm = games_[first_game + gid];
            if (first_ply[static_cast<size_t>(gid)] < 0)
                first_ply[static_cast<size_t>(gid)] = static_cast<int16_t>(ply.i64(r));
            uint32_t mv = kNoMove;
            const int64_t raw = has_raw ? move_raw.i64(r) : -1;
            if (raw >= 0 && raw <= 0x3FFFFF) {
                mv = static_cast<uint32_t>(raw);
            } else if (has_idx) {
                const int64_t idx = move_idx.i64(r);
                if (idx >= 0 && idx < 6400) {
                    int f = static_cast<int>(idx / 80), t = static_cast<int>(idx % 80);
                    if (side.i64(r) == 1) {
                        f = (7 - f / 10) * 10 + f % 10;
                        t = (7 - t / 10) * 10 + t % 10;
                    }
                    mv = make_move(static_cast<uint32_t>(f), static_cast<uint32_t>(t));
                }
            }
            moves_.push_back(mv);
            gm.stored_plies = static_cast<int16_t>(gm.stored_plies + 1);
        }
        int32_t offset = chunk_base;
        for (long long i = 0; i < n_games; ++i) {
            GameMeta& gm = games_[first_game + i];
            gm.start = offset;
            offset += gm.stored_plies;
            if (gm.plies <= 0) gm.plies = gm.stored_plies;
            // The browser and the book need games that start at the initial
            // position; the archive also holds continuation records.
            gm.ok = gm.stored_plies > 0 && first_ply[static_cast<size_t>(i)] == 0;
        }
        ++done;
        if (done % 25 == 0 || done == files.size())
            progress(QString("Архив: %1 из %2 чанков").arg(done).arg(files.size()));
    }

    real_games_ = 0;
    for (const GameMeta& gm : games_) {
        if (gm.ok && gm.source != 4) ++real_games_;
    }
    load_seconds_ = timer.elapsed() / 1000.0;
    return !games_.empty();
}

std::vector<uint32_t> ArchiveIndex::game_moves(int gid) const {
    std::vector<uint32_t> out;
    if (gid < 0 || gid >= static_cast<int>(games_.size())) return out;
    const GameMeta& gm = games_[gid];
    if (!gm.ok) return out;
    out.reserve(static_cast<size_t>(gm.stored_plies));
    for (int16_t i = 0; i < gm.stored_plies; ++i) {
        const uint32_t m = moves_[static_cast<size_t>(gm.start) + i];
        if (m == kNoMove) break;
        out.push_back(m);
    }
    return out;
}

void ArchiveIndex::build_book(int max_ply, const std::string& start_fen,
                              std::atomic<bool>* cancel,
                              const std::function<void(const QString&)>& progress) {
    max_book_ply_ = max_ply;
    struct Row {
        uint64_t key;
        uint32_t move;
        int8_t pov;
    };
    std::vector<Row> rows;
    rows.reserve(games_.size() * 24);

    int done = 0;
    const int total = static_cast<int>(games_.size());
    for (const GameMeta& gm : games_) {
        if (cancel && cancel->load()) return;
        if (++done % 5000 == 0)
            progress(QString("Архив: книга дебютов %1% (%2 из %3)")
                         .arg(100 * done / std::max(total, 1))
                         .arg(done)
                         .arg(total));
        // Opening-enumeration records have no result and would flood the book
        // with phantom draws.
        if (!gm.ok || gm.source == 4) continue;
        Engine eng = start_fen.empty() ? Engine() : Engine::from_fen(start_fen);
        if (!eng.valid()) break;
        const int limit = std::min<int>(gm.stored_plies, max_ply);
        for (int i = 0; i < limit; ++i) {
            const uint32_t mv = moves_[static_cast<size_t>(gm.start) + i];
            if (mv == kNoMove) break;
            const int side = eng.side();
            rows.push_back(Row{eng.hash(), mv,
                               static_cast<int8_t>(side == 0 ? gm.result : -gm.result)});
            if (!eng.move(mv)) break;
        }
    }

    progress("Архив: сортировка книги…");
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
        return a.key != b.key ? a.key < b.key : a.move < b.move;
    });
    book_keys_.clear();
    book_moves_.clear();
    book_pov_.clear();
    book_keys_.reserve(rows.size());
    book_moves_.reserve(rows.size());
    book_pov_.reserve(rows.size());
    for (const Row& r : rows) {
        book_keys_.push_back(r.key);
        book_moves_.push_back(r.move);
        book_pov_.push_back(r.pov);
    }
    book_positions_ = rows.empty() ? 0 : 1;
    for (size_t i = 1; i < book_keys_.size(); ++i)
        if (book_keys_[i] != book_keys_[i - 1]) ++book_positions_;
    book_ready_ = true;
    progress(QString("Архив: книга готова, %1 позиций").arg(book_positions_));
}

BookEntry ArchiveIndex::book_entry(uint64_t key) const {
    BookEntry out;
    if (!book_ready_) return out;
    auto lo = std::lower_bound(book_keys_.begin(), book_keys_.end(), key);
    auto hi = std::upper_bound(book_keys_.begin(), book_keys_.end(), key);
    if (lo == hi) return out;
    const size_t from = static_cast<size_t>(lo - book_keys_.begin());
    const size_t to = static_cast<size_t>(hi - book_keys_.begin());
    out.total = static_cast<int>(to - from);

    std::unordered_map<uint32_t, int> index;
    std::vector<BookMove> moves;
    for (size_t i = from; i < to; ++i) {
        const uint32_t m = book_moves_[i];
        auto it = index.find(m);
        int slot;
        if (it == index.end()) {
            slot = static_cast<int>(moves.size());
            index[m] = slot;
            moves.push_back(BookMove{m, 0, 0, 0, 0});
        } else {
            slot = it->second;
        }
        BookMove& bm = moves[static_cast<size_t>(slot)];
        bm.n += 1;
        if (book_pov_[i] > 0) bm.w += 1;
        else if (book_pov_[i] < 0) bm.l += 1;
        else bm.d += 1;
    }
    std::sort(moves.begin(), moves.end(),
              [](const BookMove& a, const BookMove& b) { return a.n > b.n; });
    out.moves = std::move(moves);
    return out;
}
