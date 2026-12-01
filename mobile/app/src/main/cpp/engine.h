#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "capablanca.h"

constexpr int BOARD_FILES = 10;
constexpr int BOARD_RANKS = 8;
constexpr int BOARD_SQUARES = BOARD_FILES * BOARD_RANKS;

constexpr uint32_t move_from(uint32_t m) { return m >> 10; }
constexpr uint32_t move_to(uint32_t m) { return (m >> 3) & 0x7f; }
constexpr uint32_t move_promo(uint32_t m) { return m & 0x7; }
constexpr uint32_t make_move(uint32_t from, uint32_t to, uint32_t promo = 0) {
    return (from << 10) | (to << 3) | promo;
}

std::string square_name(int sq);
std::string move_uci(uint32_t m);
uint32_t promo_from_char(char ch);

class Engine {
public:
    Engine();
    ~Engine();
    Engine(const Engine& other);
    Engine& operator=(const Engine& other);
    Engine(Engine&& other) noexcept;
    Engine& operator=(Engine&& other) noexcept;

    static Engine from_moves(const std::vector<uint32_t>& moves, const std::string& fen = {});
    static Engine from_fen(const std::string& fen);
    bool valid() const { return handle_ != nullptr; }

    int side() const;
    bool is_check() const;
    bool is_over();
    float result();
    float material();
    int draw_reason();
    uint64_t hash() const;
    int ply() const;

    std::vector<uint32_t> legal_moves();
    bool move(uint32_t m);
    int policy_index(uint32_t m) const;
    std::vector<int> pieces() const;
    std::vector<float> tensor() const;
    void write_tensor(float* out) const;

private:
    explicit Engine(CbEngine* h) : handle_(h) {}
    CbEngine* handle_ = nullptr;
};
