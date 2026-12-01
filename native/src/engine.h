// RAII wrapper over the C ABI of the Rust rules engine.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "capablanca.h"

// Board geometry: 10 files (a..j) x 8 ranks, square = rank * 10 + file.
constexpr int BOARD_FILES = 10;
constexpr int BOARD_RANKS = 8;
constexpr int BOARD_SQUARES = BOARD_FILES * BOARD_RANKS;

// Packed move layout, identical to the Python side.
constexpr uint32_t move_from(uint32_t m) { return m >> 10; }
constexpr uint32_t move_to(uint32_t m) { return (m >> 3) & 0x7f; }
constexpr uint32_t move_promo(uint32_t m) { return m & 0x7; }
constexpr uint32_t make_move(uint32_t from, uint32_t to, uint32_t promo = 0) {
    return (from << 10) | (to << 3) | promo;
}

// File letters a..j, rank 1..8 — the move notation used everywhere in the UI.
std::string square_name(int sq);
// "e2e4", with the promotion piece letter when there is one ("e7e8q", "e7e8c").
std::string move_uci(uint32_t m);
// Maps 'n','b','r','q','a','c' (case-insensitive) to packed promo code 2..7, or 0.
uint32_t promo_from_char(char ch);

class Engine {
public:
    Engine();
    ~Engine();
    Engine(const Engine& other);
    Engine& operator=(const Engine& other);
    Engine(Engine&& other) noexcept;
    Engine& operator=(Engine&& other) noexcept;

    // Replay a move list from the start position (or from `fen` when it is not
    // empty, which is how variants with another layout are played). The result
    // is an invalid engine when a move is illegal or the FEN is malformed.
    static Engine from_moves(const std::vector<uint32_t>& moves, const std::string& fen = {});
    static Engine from_fen(const std::string& fen);
    bool valid() const { return handle_ != nullptr; }

    int side() const;                 // 0 white, 1 black
    bool is_check() const;
    bool is_over();
    float result();                   // White POV
    float material();
    int draw_reason();
    uint64_t hash() const;
    int ply() const;

    std::vector<uint32_t> legal_moves();
    bool move(uint32_t m);
    int policy_index(uint32_t m) const;
    std::vector<int> pieces() const;  // (colour, type, square) triples
    std::vector<float> tensor() const;

private:
    explicit Engine(CbEngine* h) : handle_(h) {}
    CbEngine* handle_ = nullptr;
};
