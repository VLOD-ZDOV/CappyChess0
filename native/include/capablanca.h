// C ABI of the Capablanca rules engine (rust_engine/src/capi.rs).
// The native GUI links against the Rust static library; nothing else of the
// engine is exposed. Keep this header and capi.rs in sync.

#pragma once

#include <cstdint>

extern "C" {

typedef struct CbEngine CbEngine;

CbEngine* cb_new(void);
CbEngine* cb_from_moves(const uint32_t* moves, int n);
CbEngine* cb_from_fen(const char* fen);
CbEngine* cb_copy(const CbEngine* e);
void      cb_free(CbEngine* e);

int        cb_side(const CbEngine* e);      // 0 white, 1 black, -1 null
int        cb_is_check(const CbEngine* e);
int        cb_is_over(CbEngine* e);
float      cb_result(CbEngine* e);          // White POV, +-1 / 0
int        cb_draw_reason(CbEngine* e);
float      cb_material(CbEngine* e);        // White POV, +-1 / +-0.5 / 0
uint64_t   cb_hash(const CbEngine* e);
int        cb_ply(const CbEngine* e);

int  cb_legal(CbEngine* e, uint32_t* out, int cap);
int  cb_move(CbEngine* e, uint32_t m);      // 1 ok, 0 illegal
int  cb_policy_idx(const CbEngine* e, uint32_t m);
int  cb_pieces(const CbEngine* e, int* out, int cap);   // (colour, type, square) triples
int  cb_tensor(const CbEngine* e, float* out, int cap); // 139*80 floats, zeroed buffer
int  cb_abi_version(void);
}
