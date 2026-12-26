# Rust rules engine (`capablanca_engine`)

Bitboard rules engine for 10x8 Capablanca Chess and Gothic Chess. It is the single source of truth for board representation, legal move generation, hashing, repetition tracking, and 139-plane neural network input encoding across every frontend in this repository.

## What is here

| File | Purpose |
| --- | --- |
| `Cargo.toml` | Crate config with `python` (PyO3 cdylib) and `capi` (C ABI staticlib) features |
| `src/lib.rs` | Bitboard move generator (10x8 + Archbishop + Chancellor), castling, en passant, Zobrist hashing, 139-plane tensor encoder, PyO3 bindings |
| `src/capi.rs` | Plain C ABI (`cb_*`) linked by the desktop Qt6 GUI and Android JNI bridge |

## Build

### Python extension (for `python_src/`)

```bash
cd rust_engine
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release
```

### Static library with C ABI (for `native/` and `mobile/`)

```bash
cargo build --release --no-default-features --features capi \
      --manifest-path rust_engine/Cargo.toml
```

Keep the `python` feature disabled for C ABI builds so the static library stays free of PyO3 / Python symbols.

## Encoding contract

- **Board size:** 10 files (`a`..`j`) x 8 ranks (`1`..`8`), 80 squares (`sq = rank * 10 + file`).
- **Packed move integer:** `(from << 10) | (to << 3) | promo`, where `promo` is `0` (none) or `1..6` (`N, B, R, Q, A, C`).
- **Policy index:** 7000 moves (`from * 70 + move_type`), covering queen/archbishop/chancellor directions, knight jumps, and promotions.
- **NN input planes:** `139 x 8 x 10` (8-ply piece history, repetition flags, side to move, castling rights, en passant, 50-move counter, and coordinate planes).
- **C ABI header:** mirrored in `native/include/capablanca.h` and `mobile/app/src/main/cpp/capablanca.h`.
