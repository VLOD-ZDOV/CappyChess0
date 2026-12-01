// Reader for the self-play archive: numpy .npz metadata plus an opening-book
// index built by replaying the games through the rules engine.
//
// The archive stores one .npz per iteration. Entries are uncompressed (np.savez,
// not savez_compressed), so a reader only has to walk the local zip headers and
// parse the small .npy header that precedes every array.

#pragma once

#include <QString>

#include <atomic>
#include <functional>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct NpyArray {
    std::string descr;              // "<i4", "<i2", "<i1", "<f2" ...
    std::vector<long long> shape;
    std::vector<char> bytes;

    long long count() const;
    int elem_size() const;
    int64_t i64(long long i) const;
    double f64(long long i) const;
};

class NpzFile {
public:
    bool open(const QString& path, QString* error);
    bool has(const std::string& name) const { return entries_.count(name) > 0; }
    // Reads one member; entries the archive does not need are never touched.
    bool read(const std::string& name, NpyArray* out, QString* error) const;

private:
    struct Entry {
        size_t offset = 0;
        size_t size = 0;
    };
    std::vector<char> raw_;
    std::map<std::string, Entry> entries_;
};

// One finished game as the browser shows it.
struct GameMeta {
    int32_t start = 0;         // first index in ArchiveIndex::moves
    int16_t stored_plies = 0;  // entries stored in moves_
    int16_t plies = 0;         // recorded game length (g_plies)
    int8_t result = 0;         // +1 white, -1 black, 0 draw
    int8_t term = 0;           // how it ended (archive g_term)
    int8_t source = 0;         // 0 self-play, 1 match, 2 fsf, 3 human, 4 opening book
    int32_t iter = 0;          // training iteration
    bool ok = true;            // replayable from the start position
};

struct BookMove {
    uint32_t move = 0;
    int n = 0, w = 0, d = 0, l = 0;
};

struct BookEntry {
    int total = 0;
    std::vector<BookMove> moves;
};

class ArchiveIndex {
public:
    // Phase 1: games and moves. Fast enough to run on startup in a thread.
    bool load_meta(const QString& dir, std::atomic<bool>* cancel,
                   const std::function<void(const QString&)>& progress);
    // Phase 2: replay the openings and count results per position+move.
    void build_book(int max_ply, const std::string& start_fen, std::atomic<bool>* cancel,
                    const std::function<void(const QString&)>& progress);

    int game_count() const { return static_cast<int>(games_.size()); }
    int real_game_count() const { return real_games_; }
    const GameMeta& game(int gid) const { return games_[gid]; }
    std::vector<uint32_t> game_moves(int gid) const;
    bool book_ready() const { return book_ready_; }
    BookEntry book_entry(uint64_t key) const;
    int book_positions() const { return book_positions_; }
    int max_book_ply() const { return max_book_ply_; }
    double load_seconds() const { return load_seconds_; }
    QString directory() const { return dir_; }

private:
    QString dir_;
    std::vector<GameMeta> games_;
    std::vector<uint32_t> moves_;      // UINT32_MAX marks a move not stored
    std::vector<uint64_t> book_keys_;  // sorted
    std::vector<uint32_t> book_moves_;
    std::vector<int8_t> book_pov_;
    bool book_ready_ = false;
    int book_positions_ = 0;
    int max_book_ply_ = 32;
    int real_games_ = 0;
    double load_seconds_ = 0.0;
};
