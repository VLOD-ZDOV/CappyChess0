#include "engine.h"

#include <cctype>
#include <utility>

namespace {
constexpr int kTensorSize = 139 * 80;
}

std::string square_name(int sq) {
    int file = sq % BOARD_FILES;
    int rank = sq / BOARD_FILES;
    if (file < 0 || file >= BOARD_FILES || rank < 0 || rank >= BOARD_RANKS) return {};
    return {char('a' + file), char('1' + rank)};
}

std::string move_uci(uint32_t m) {
    std::string out = square_name(static_cast<int>(move_from(m))) +
                      square_name(static_cast<int>(move_to(m)));
    uint32_t p = move_promo(m);
    static const char kPromos[] = "--nbrqac";
    if (p > 1 && p < 8) out.push_back(kPromos[p]);
    return out;
}

uint32_t promo_from_char(char ch) {
    switch (std::tolower(static_cast<unsigned char>(ch))) {
        case 'n': return 2;
        case 'b': return 3;
        case 'r': return 4;
        case 'q': return 5;
        case 'a': return 6;
        case 'c': return 7;
        default: return 0;
    }
}

Engine::Engine() : handle_(cb_new()) {}
Engine::~Engine() { cb_free(handle_); }
Engine::Engine(const Engine& other)
    : handle_(other.handle_ ? cb_copy(other.handle_) : nullptr) {}

Engine& Engine::operator=(const Engine& other) {
    if (this != &other) {
        cb_free(handle_);
        handle_ = other.handle_ ? cb_copy(other.handle_) : nullptr;
    }
    return *this;
}

Engine::Engine(Engine&& other) noexcept : handle_(other.handle_) { other.handle_ = nullptr; }

Engine& Engine::operator=(Engine&& other) noexcept {
    if (this != &other) {
        cb_free(handle_);
        handle_ = other.handle_;
        other.handle_ = nullptr;
    }
    return *this;
}

Engine Engine::from_fen(const std::string& fen) {
    return fen.empty() ? Engine() : Engine(cb_from_fen(fen.c_str()));
}

Engine Engine::from_moves(const std::vector<uint32_t>& moves, const std::string& fen) {
    Engine e = fen.empty() ? Engine() : Engine::from_fen(fen);
    if (!e.valid()) return e;
    for (uint32_t m : moves) {
        if (!e.move(m)) return Engine(nullptr);
    }
    return e;
}

int Engine::side() const { return cb_side(handle_); }
bool Engine::is_check() const { return cb_is_check(handle_) != 0; }
bool Engine::is_over() { return cb_is_over(handle_) != 0; }
float Engine::result() { return cb_result(handle_); }
float Engine::material() { return cb_material(handle_); }
int Engine::draw_reason() { return cb_draw_reason(handle_); }
uint64_t Engine::hash() const { return cb_hash(handle_); }
int Engine::ply() const { return cb_ply(handle_); }

std::vector<uint32_t> Engine::legal_moves() {
    std::vector<uint32_t> out(512);
    int n = cb_legal(handle_, out.data(), static_cast<int>(out.size()));
    if (n < 0) {
        out.resize(2048);
        n = cb_legal(handle_, out.data(), static_cast<int>(out.size()));
    }
    out.resize(n > 0 ? static_cast<size_t>(n) : 0);
    return out;
}

bool Engine::move(uint32_t m) { return cb_move(handle_, m) != 0; }
int Engine::policy_index(uint32_t m) const { return cb_policy_idx(handle_, m); }

std::vector<int> Engine::pieces() const {
    std::vector<int> out(40 * 3);
    int n = cb_pieces(handle_, out.data(), static_cast<int>(out.size()));
    if (n < 0) return {};
    out.resize(static_cast<size_t>(n) * 3);
    return out;
}

std::vector<float> Engine::tensor() const {
    std::vector<float> out(kTensorSize, 0.0f);
    cb_tensor(handle_, out.data(), kTensorSize);
    return out;
}

void Engine::write_tensor(float* out) const {
    std::fill(out, out + kTensorSize, 0.0f);
    cb_tensor(handle_, out, kTensorSize);
}
