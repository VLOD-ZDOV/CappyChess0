//! Plain C ABI for non-Python frontends (the Qt6 GUI).
//!
//! The GUI needs rules only: it drives its own search and network inference in
//! C++. Everything here is a thin wrapper over `CapablancaEngine`, so the rules
//! stay in one place and cannot drift between the Python and native frontends.
//!
//! Imported by `native/include/capablanca.h`. Keep the two in sync: the types
//! and the order of the arguments are part of the contract.
//!
//! Rules for callers:
//!  * every pointer returned by `cb_new`/`cb_from_moves`/`cb_copy` owns its
//!    state and must be released with `cb_free`;
//!  * `cb_legal`/`cb_pieces`/`cb_tensor` fill caller buffers and return the
//!    number of entries written, or -1 when the buffer is too small;
//!  * a move is the same packed integer the Python side uses:
//!    `(from << 10) | (to << 3) | promo`, promo 0 = none, 1..6 = N B R Q A C.

use std::os::raw::c_int;

use crate::{CapablancaEngine, HISTORY_LEN, TOTAL_INPUT_PLANES};

/// Opaque handle. The C++ side only ever sees `CbEngine*`.
pub struct CbEngine {
    inner: CapablancaEngine,
}

impl CbEngine {
    fn from_engine(inner: CapablancaEngine) -> *mut CbEngine {
        Box::into_raw(Box::new(CbEngine { inner }))
    }
}

fn as_mut<'a>(e: *mut CbEngine) -> Option<&'a mut CbEngine> {
    if e.is_null() { None } else { Some(unsafe { &mut *e }) }
}

fn as_ref<'a>(e: *const CbEngine) -> Option<&'a CbEngine> {
    if e.is_null() { None } else { Some(unsafe { &*e }) }
}

/// Fresh game from the Capablanca start position.
#[no_mangle]
pub extern "C" fn cb_new() -> *mut CbEngine {
    CbEngine::from_engine(CapablancaEngine::new())
}

/// Position from a FEN (variants with a different starting layout).
#[no_mangle]
pub unsafe extern "C" fn cb_from_fen(fen: *const std::os::raw::c_char) -> *mut CbEngine {
    if fen.is_null() {
        return std::ptr::null_mut();
    }
    let text = match std::ffi::CStr::from_ptr(fen).to_str() {
        Ok(t) => t,
        Err(_) => return std::ptr::null_mut(),
    };
    match CapablancaEngine::from_fen(text) {
        Ok(eng) => CbEngine::from_engine(eng),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Position reached by replaying `moves` from the start. Returns null if any
/// move is illegal, so a truncated game log cannot silently produce a wrong board.
#[no_mangle]
pub unsafe extern "C" fn cb_from_moves(moves: *const u32, n: c_int) -> *mut CbEngine {
    let mut eng = CapablancaEngine::new();
    if n > 0 && !moves.is_null() {
        for i in 0..n as usize {
            let m = *moves.add(i);
            if !eng.make_move_int(m) {
                return std::ptr::null_mut();
            }
        }
    }
    CbEngine::from_engine(eng)
}

/// Deep copy: the search replays lines on copies instead of rebuilding them.
#[no_mangle]
pub extern "C" fn cb_copy(e: *const CbEngine) -> *mut CbEngine {
    match as_ref(e) {
        Some(x) => CbEngine::from_engine(x.inner.copy()),
        None => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn cb_free(e: *mut CbEngine) {
    if !e.is_null() {
        unsafe { drop(Box::from_raw(e)) };
    }
}

/// 0 = white to move, 1 = black.
#[no_mangle]
pub extern "C" fn cb_side(e: *const CbEngine) -> c_int {
    as_ref(e).map(|x| x.inner.side_to_move() as c_int).unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn cb_is_check(e: *const CbEngine) -> c_int {
    as_ref(e).map(|x| x.inner.is_check() as c_int).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn cb_is_over(e: *mut CbEngine) -> c_int {
    as_mut(e).map(|x| x.inner.is_game_over() as c_int).unwrap_or(1)
}

/// Game result from White's point of view: +1 / 0 / -1. Only meaningful when
/// the game is over; a running position is 0.
#[no_mangle]
pub extern "C" fn cb_result(e: *mut CbEngine) -> f32 {
    as_mut(e).map(|x| x.inner.game_result()).unwrap_or(0.0)
}

/// Draw reason: 0 stalemate, 1 fifty-move, 2 repetition, 3 material, -1 not a draw.
#[no_mangle]
pub extern "C" fn cb_draw_reason(e: *mut CbEngine) -> c_int {
    as_mut(e).map(|x| x.inner.draw_reason()).unwrap_or(-1)
}

/// Material verdict from White's POV, rounded to +-1 / +-0.5 / 0.
#[no_mangle]
pub extern "C" fn cb_material(e: *mut CbEngine) -> f32 {
    as_mut(e).map(|x| x.inner.material_result()).unwrap_or(0.0)
}

/// Transposition key; equal for the same position reached by different moves.
#[no_mangle]
pub extern "C" fn cb_hash(e: *const CbEngine) -> u64 {
    as_ref(e).map(|x| x.inner.position_hash()).unwrap_or(0)
}

/// Number of plies stored in the position history (0 at the start).
#[no_mangle]
pub extern "C" fn cb_ply(e: *const CbEngine) -> c_int {
    as_ref(e)
        .map(|x| x.inner.board_history.len().saturating_sub(1) as c_int)
        .unwrap_or(0)
}

/// Legal moves of the current position into `out` (capacity `cap`).
#[no_mangle]
pub unsafe extern "C" fn cb_legal(e: *mut CbEngine, out: *mut u32, cap: c_int) -> c_int {
    let Some(x) = as_mut(e) else { return -1 };
    let moves = x.inner.get_legal_moves_int();
    if cap < 0 || out.is_null() || moves.len() > cap as usize {
        return -1;
    }
    for (i, m) in moves.iter().enumerate() {
        *out.add(i) = *m;
    }
    moves.len() as c_int
}

/// Apply a packed move. 1 = applied, 0 = illegal (state unchanged).
#[no_mangle]
pub extern "C" fn cb_move(e: *mut CbEngine, m: u32) -> c_int {
    as_mut(e).map(|x| x.inner.make_move_int(m) as c_int).unwrap_or(0)
}

/// Policy index 0..7000 of a packed move in the current position, or -1.
#[no_mangle]
pub extern "C" fn cb_policy_idx(e: *const CbEngine, m: u32) -> c_int {
    match as_ref(e).and_then(|x| x.inner.move_int_to_policy_idx(m)) {
        Some(i) => i as c_int,
        None => -1,
    }
}

/// Pieces into `out` as triples (colour, piece_type, square); 40 is enough.
/// Returns the number of triples written, or -1 when `cap` is too small.
#[no_mangle]
pub unsafe extern "C" fn cb_pieces(e: *const CbEngine, out: *mut c_int, cap: c_int) -> c_int {
    let Some(x) = as_ref(e) else { return -1 };
    let pieces = x.inner.get_pieces();
    let need = pieces.len() * 3;
    if cap < need as c_int || out.is_null() {
        return -1;
    }
    for (i, &(color, ptype, sq)) in pieces.iter().enumerate() {
        *out.add(i * 3) = color as c_int;
        *out.add(i * 3 + 1) = ptype as c_int;
        *out.add(i * 3 + 2) = sq as c_int;
    }
    pieces.len() as c_int
}

/// Network input planes for the current position, row-major
/// `[139][8][10]` float32. The buffer must already be zeroed; missing history
/// slots stay zero. Returns the number of floats written.
#[no_mangle]
pub unsafe extern "C" fn cb_tensor(e: *const CbEngine, out: *mut f32, cap: c_int) -> c_int {
    let need = TOTAL_INPUT_PLANES * 80;
    let Some(x) = as_ref(e) else { return -1 };
    if out.is_null() || cap < need as c_int {
        return -1;
    }
    let hist = &x.inner.board_history[..x.inner.board_history.len().min(HISTORY_LEN)];
    let reps = x.inner.rep_flags();
    let buf = std::slice::from_raw_parts_mut(out, need);
    crate::boards_to_tensor_slice(
        buf,
        hist,
        &reps,
        x.inner.board.side,
        x.inner.board.halfmove_clock,
        x.inner.board.castling,
    );
    need as c_int
}

/// Unused today, kept so the header and the implementation stay honest about
/// what the GUI is allowed to assume.
#[no_mangle]
pub extern "C" fn cb_abi_version() -> c_int {
    1
}
