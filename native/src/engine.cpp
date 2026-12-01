#include "engine.h"

#include <utility>

std::string square_name(int sq) {
    if (sq < 0 || sq >= BOARD_SQUARES) return "-";
    std::string s;
    s += static_cast<char>('a' + sq % BOARD_FILES);
    s += static_cast<char>('1' + sq / BOARD_FILES);
    return s;
}

std::string move_uci(uint32_t m) {
    // Packed promo codes match Rust lib.rs: 0=none, 2=N, 3=B, 4=R, 5=Q, 6=A, 7=C.
    static const char* promo_letters = "--nbrqac";
    std::string s = square_name(static_cast<int>(move_from(m))) +
                    square_name(static_cast<int>(move_to(m)));
    uint32_t p = move_promo(m);
    if (p > 1 && p < 8) s += promo_letters[p];
    return s;
}

uint32_t promo_from_char(char ch) {
    switch (ch) {
        case 'n': case 'N': return 2;
        case 'b': case 'B': return 3;
        case 'r': case 'R': return 4;
        case 'q': case 'Q': return 5;
        case 'a': case 'A': return 6;
        case 'c': case 'C': return 7;
        default: return 0;
    }
}

Engine::Engine() : handle_(cb_new()) {}

Engine::~Engine() {
    if (handle_) cb_free(handle_);
}

Engine::Engine(const Engine& other) : handle_(other.handle_ ? cb_copy(other.handle_) : nullptr) {}

Engine& Engine::operator=(const Engine& other) {
    if (this != &other) {
        CbEngine* fresh = other.handle_ ? cb_copy(other.handle_) : nullptr;
        if (handle_) cb_free(handle_);
        handle_ = fresh;
    }
    return *this;
}

Engine::Engine(Engine&& other) noexcept : handle_(other.handle_) { other.handle_ = nullptr; }

Engine& Engine::operator=(Engine&& other) noexcept {
    if (this != &other) {
        if (handle_) cb_free(handle_);
        handle_ = other.handle_;
        other.handle_ = nullptr;
    }
    return *this;
}

Engine Engine::from_fen(const std::string& fen) {
    return Engine(cb_from_fen(fen.c_str()));
}

Engine Engine::from_moves(const std::vector<uint32_t>& moves, const std::string& fen) {
    if (fen.empty()) return Engine(cb_from_moves(moves.data(), static_cast<int>(moves.size())));
    Engine e(cb_from_fen(fen.c_str()));
    if (!e.valid()) return e;
    for (uint32_t m : moves) {
        if (!e.move(m)) return Engine();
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
    std::vector<uint32_t> out(256);
    int n = cb_legal(handle_, out.data(), static_cast<int>(out.size()));
    if (n <= 0) return {};
    out.resize(static_cast<size_t>(n));
    return out;
}

bool Engine::move(uint32_t m) { return cb_move(handle_, m) != 0; }

int Engine::policy_index(uint32_t m) const { return cb_policy_idx(handle_, m); }

std::vector<int> Engine::pieces() const {
    std::vector<int> out(40 * 3);
    int n = cb_pieces(handle_, out.data(), static_cast<int>(out.size()));
    if (n <= 0) return {};
    out.resize(static_cast<size_t>(n) * 3);
    return out;
}

std::vector<float> Engine::tensor() const {
    static constexpr int kPlanes = 139;
    std::vector<float> out(static_cast<size_t>(kPlanes) * 80, 0.0f);
    int n = cb_tensor(handle_, out.data(), static_cast<int>(out.size()));
    if (n <= 0) return {};
    return out;
}
