// src/lib.rs — Capablanca Chess Engine (10x8 board)
use pyo3::prelude::*;
use numpy::{PyArray1, PyArray2, PyReadonlyArray2, PyReadonlyArray1, IntoPyArray, PyUntypedArrayMethods};
use ndarray::Array2;
use rayon::prelude::*;

type BB = u128;
const BOARD_MASK: BB = (1u128 << 80) - 1;

fn file_mask(f: u32) -> BB {
    let mut m: BB = 0;
    for r in 0..8u32 { m |= 1u128 << (r * 10 + f); }
    m
}

fn rank_mask(r: u32) -> BB { ((1u128 << 10) - 1) << (r * 10) }
fn not_file_a() -> BB { !file_mask(0) & BOARD_MASK }
fn not_file_b() -> BB { !file_mask(1) & BOARD_MASK }
fn not_file_i() -> BB { !file_mask(8) & BOARD_MASK }
fn not_file_j() -> BB { !file_mask(9) & BOARD_MASK }

// Pre-computed attack tables — computed once at startup.
// Speeds up gen_pseudo_legal by 2-3x: no mask recomputation on each call.
use std::sync::OnceLock;

// Single OnceLock for the pair: init_attack_tables() computes BOTH knight and
// king tables in one pass, so storing them together avoids running the whole
// init twice (separate locks made knight_attacks/king_attacks each trigger a
// full recompute of both). One-time startup cost, but cleaner and free.
static ATTACK_TABLES: OnceLock<([BB; 80], [BB; 80])> = OnceLock::new();

fn init_attack_tables() -> ([BB; 80], [BB; 80]) {
    let mut knights = [0u128; 80];
    let mut kings   = [0u128; 80];
    for sq in 0u32..80 {
        let b: BB = 1u128 << sq;
        let mut m: BB = 0;
        m |= (b << 21) & not_file_a();
        m |= (b << 19) & not_file_j();
        m |= (b >> 19) & not_file_a();
        m |= (b >> 21) & not_file_j();
        m |= (b << 12) & not_file_a() & not_file_b();
        m |= (b << 8)  & not_file_i() & not_file_j();
        m |= (b >> 8)  & not_file_a() & not_file_b();
        m |= (b >> 12) & not_file_i() & not_file_j();
        knights[sq as usize] = m & BOARD_MASK;

        let not_a = not_file_a(); let not_j = not_file_j();
        let mut k: BB = 0;
        k |= b << 10; k |= b >> 10;
        k |= (b << 1) & not_a; k |= (b >> 1) & not_j;
        k |= (b << 11) & not_a; k |= (b << 9) & not_j;
        k |= (b >> 9)  & not_a; k |= (b >> 11) & not_j;
        kings[sq as usize] = k & BOARD_MASK;
    }
    (knights, kings)
}

fn knight_attacks(sq: u32) -> BB {
    ATTACK_TABLES.get_or_init(init_attack_tables).0[sq as usize]
}

// Лучи на пустой доске, по направлениям DIRS. Первый блокер ищется одной
// инструкцией (tz/lz) вместо пошагового обхода — это половина цены gen_legal.
const DIRS: [i32; 8] = [10, 1, 11, 9, -10, -1, -9, -11];  // первые 4 растут по индексу
static RAYS: OnceLock<[[BB; 80]; 8]> = OnceLock::new();

fn init_rays() -> [[BB; 80]; 8] {
    let mut r = [[0u128; 80]; 8];
    for (d, &delta) in DIRS.iter().enumerate() {
        for sq in 0u32..80 { r[d][sq as usize] = ray_attacks(sq, 0, delta); }
    }
    r
}

#[inline(always)]
fn slide(rays: &[[BB; 80]; 8], d: usize, sq: u32, occ: BB) -> BB {
    let ray = rays[d][sq as usize];
    let blk = ray & occ;
    if blk == 0 { return ray; }
    let b = if d < 4 { blk.trailing_zeros() } else { 127 - blk.leading_zeros() };
    ray ^ rays[d][b as usize]
}

#[inline(always)]
fn rook_fast(rays: &[[BB; 80]; 8], sq: u32, occ: BB) -> BB {
    slide(rays, 0, sq, occ) | slide(rays, 1, sq, occ) | slide(rays, 4, sq, occ) | slide(rays, 5, sq, occ)
}

#[inline(always)]
fn bishop_fast(rays: &[[BB; 80]; 8], sq: u32, occ: BB) -> BB {
    slide(rays, 2, sq, occ) | slide(rays, 3, sq, occ) | slide(rays, 6, sq, occ) | slide(rays, 7, sq, occ)
}

#[inline(always)]
fn rays() -> &'static [[BB; 80]; 8] { RAYS.get_or_init(init_rays) }

fn ray_attacks(sq: u32, occupancy: BB, delta: i32) -> BB {
    let mut attacks: BB = 0;
    let mut current = sq as i32 + delta;
    loop {
        if current < 0 || current >= 80 { break; }
        let curr_file = (current % 10) as u32;
        if delta == 1 || delta == -1 {
            if delta == 1 && curr_file == 0 { break; }
            if delta == -1 && curr_file == 9 { break; }
        }
        if (delta == 11 || delta == -9) && curr_file == 0 { break; }
        if (delta == 9 || delta == -11) && curr_file == 9 { break; }
        let sq_bb: BB = 1u128 << current;
        attacks |= sq_bb;
        if occupancy & sq_bb != 0 { break; }
        current += delta;
    }
    attacks
}

#[cfg(test)]
fn bishop_attacks_slow(sq: u32, occ: BB) -> BB { ray_attacks(sq, occ, 11) | ray_attacks(sq, occ, 9) | ray_attacks(sq, occ, -9) | ray_attacks(sq, occ, -11) }
#[cfg(test)]
fn rook_attacks_slow(sq: u32, occ: BB) -> BB { ray_attacks(sq, occ, 10) | ray_attacks(sq, occ, -10) | ray_attacks(sq, occ, 1) | ray_attacks(sq, occ, -1) }
#[inline]
fn bishop_attacks(sq: u32, occ: BB) -> BB { bishop_fast(rays(), sq, occ) }
#[inline]
fn rook_attacks(sq: u32, occ: BB) -> BB { rook_fast(rays(), sq, occ) }
fn queen_attacks(sq: u32, occ: BB) -> BB { bishop_attacks(sq, occ) | rook_attacks(sq, occ) }
fn archbishop_attacks(sq: u32, occ: BB) -> BB { bishop_attacks(sq, occ) | knight_attacks(sq) }
fn chancellor_attacks(sq: u32, occ: BB) -> BB { rook_attacks(sq, occ) | knight_attacks(sq) }

fn king_attacks(sq: u32) -> BB {
    ATTACK_TABLES.get_or_init(init_attack_tables).1[sq as usize]
}

fn white_pawn_attacks(pawns: BB) -> BB { ((pawns & not_file_j()) << 11) | ((pawns & not_file_a()) << 9) } // FIX: pre-shift masks
fn black_pawn_attacks(pawns: BB) -> BB { ((pawns & not_file_j()) >> 9) | ((pawns & not_file_a()) >> 11) } // FIX: pre-shift masks

const PAWN: usize = 0; const KNIGHT: usize = 1; const BISHOP: usize = 2; const ROOK: usize = 3;
const QUEEN: usize = 4; const ARCH: usize = 5; const CHANC: usize = 6; const KING: usize = 7;

#[derive(Clone)]
pub struct Board {
    pub pieces: [[BB; 8]; 2],
    pub side: usize,
    pub castling: u8,
    pub ep_square: Option<u8>,
    pub halfmove_clock: u32,
    pub fullmove: u32,
}

impl Board {
    fn all_pieces(&self, color: usize) -> BB { self.pieces[color].iter().fold(0, |a, &b| a | b) }
    fn occupancy(&self) -> BB { self.all_pieces(0) | self.all_pieces(1) }

    fn start() -> Self {
        let mut b = Board { pieces: [[0; 8]; 2], side: 0, castling: 0b1111, ep_square: None, halfmove_clock: 0, fullmove: 1 };
        let white_back = [(ROOK, 0), (KNIGHT, 1), (ARCH, 2), (BISHOP, 3), (QUEEN, 4), (KING, 5), (BISHOP, 6), (CHANC, 7), (KNIGHT, 8), (ROOK, 9)];
        for (pt, f) in white_back { b.pieces[0][pt] |= 1u128 << f; }
        b.pieces[0][PAWN] = rank_mask(1);
        let black_back = [(ROOK, 0), (KNIGHT, 1), (ARCH, 2), (BISHOP, 3), (QUEEN, 4), (KING, 5), (BISHOP, 6), (CHANC, 7), (KNIGHT, 8), (ROOK, 9)];
        for (pt, f) in black_back { b.pieces[1][pt] |= 1u128 << (70 + f); }
        b.pieces[1][PAWN] = rank_mask(6);
        b
    }

    fn attacks_by(&self, color: usize) -> BB {
        let occ = self.occupancy();
        let mut att: BB = 0;
        if color == 0 { att |= white_pawn_attacks(self.pieces[0][PAWN]); }
        else { att |= black_pawn_attacks(self.pieces[1][PAWN]); }
        for sq in bb_iter(self.pieces[color][KNIGHT] | self.pieces[color][ARCH] | self.pieces[color][CHANC]) { att |= knight_attacks(sq); }
        for sq in bb_iter(self.pieces[color][BISHOP] | self.pieces[color][ARCH] | self.pieces[color][QUEEN]) { att |= bishop_attacks(sq, occ); }
        for sq in bb_iter(self.pieces[color][ROOK] | self.pieces[color][CHANC] | self.pieces[color][QUEEN]) { att |= rook_attacks(sq, occ); }
        for sq in bb_iter(self.pieces[color][KING]) { att |= king_attacks(sq); }
        att
    }

    // Эквивалент `pieces[color][KING] & attacks_by(1 - color) != 0`, но лучи
    // пускаются от короля, а не от всех фигур соперника (атаки симметричны).
    fn in_check(&self, color: usize) -> bool {
        let kings = self.pieces[color][KING];
        if kings == 0 { return false; }
        Self::attacked_by_set(&self.pieces[1 - color], 1 - color, kings, self.occupancy(), !0)
    }

    // Бьёт ли сторона `them` (фигуры `t`, из которых вычтено `keep == 0`)
    // хоть одно поле из `targets` при занятости `occ`.
    #[inline(always)]
    fn attacked_by_set(t: &[BB; 8], them: usize, targets: BB, occ: BB, keep: BB) -> bool {
        let pawns = t[PAWN] & keep;
        let pawn_att = if them == 0 { white_pawn_attacks(pawns) } else { black_pawn_attacks(pawns) };
        if pawn_att & targets != 0 { return true; }
        let r = rays();
        let n_like = (t[KNIGHT] | t[ARCH] | t[CHANC]) & keep;
        let b_like = (t[BISHOP] | t[ARCH] | t[QUEEN]) & keep;
        let r_like = (t[ROOK] | t[CHANC] | t[QUEEN]) & keep;
        let k = t[KING] & keep;
        for sq in bb_iter(targets) {
            if knight_attacks(sq) & n_like != 0 { return true; }
            if king_attacks(sq) & k != 0 { return true; }
            if b_like != 0 && bishop_fast(r, sq, occ) & b_like != 0 { return true; }
            if r_like != 0 && rook_fast(r, sq, occ) & r_like != 0 { return true; }
        }
        false
    }

    // Тот же ответ, что `clone + apply_move + !in_check(side)`, без копии доски.
    // Рокировка и взятие на проходе снимают больше одной фигуры — для них
    // остаётся честный путь через apply_move.
    fn move_is_legal(&self, f: u32, t: u32, p: Option<usize>) -> bool {
        let us = self.side;
        let fbb = 1u128 << f; let tbb = 1u128 << t;
        let kings = self.pieces[us][KING];
        let is_king = kings & fbb != 0;
        let is_ep = self.pieces[us][PAWN] & fbb != 0 && self.ep_square == Some(t as u8);
        let castle = is_king && (t as i32 - f as i32).abs() == 3;
        if is_ep || castle || kings.count_ones() > 1 {
            let mut b = self.clone(); b.apply_move(f, t, p); return !b.in_check(us);
        }
        if kings == 0 { return true; }
        let target = if is_king { tbb } else { kings };
        let occ = (self.occupancy() & !fbb) | tbb;
        !Self::attacked_by_set(&self.pieces[1 - us], 1 - us, target, occ, !tbb)
    }

    #[cfg(test)]
    fn in_check_slow(&self, color: usize) -> bool { (self.pieces[color][KING] & self.attacks_by(1 - color)) != 0 }

    fn gen_pseudo_legal(&self) -> Vec<(u32, u32, Option<usize>)> {
        let mut moves = Vec::with_capacity(128);
        let us = self.side; let them = 1 - us;
        let occ = self.occupancy();
        let our_pieces = self.all_pieces(us);
        let their_pieces = self.all_pieces(them);
        let empty = !occ & BOARD_MASK;
        let pawns = self.pieces[us][PAWN];

        if us == 0 {
            let push1 = (pawns << 10) & empty;
            let push2 = ((pawns & rank_mask(1)) << 10 & empty) << 10 & empty;
            let cap_r = ((pawns & not_file_j()) << 11) & their_pieces; // FIX: pre-shift mask
            let cap_l = ((pawns & not_file_a()) << 9)  & their_pieces; // FIX: pre-shift mask
            for to in bb_iter(push1) { add_pawn_move(to - 10, to, us, &mut moves); }
            for to in bb_iter(push2) { moves.push((to - 20, to, None)); }
            // FIX: split loops — OR combination loses moves when two pawns attack the same square
            for to in bb_iter(cap_r) { add_pawn_move(to - 11, to, us, &mut moves); }
            for to in bb_iter(cap_l) { add_pawn_move(to - 9, to, us, &mut moves); }
            if let Some(ep) = self.ep_square {
                let attackers = ((1u128 << ep >> 11) & not_file_j() | (1u128 << ep >> 9) & not_file_a()) & pawns;
                for from in bb_iter(attackers) { moves.push((from, ep as u32, None)); }
            }
        } else {
            let push1 = (pawns >> 10) & empty;
            let push2 = ((pawns & rank_mask(6)) >> 10 & empty) >> 10 & empty;
            let cap_r = ((pawns & not_file_j()) >> 9)  & their_pieces; // FIX: pre-shift mask
            let cap_l = ((pawns & not_file_a()) >> 11) & their_pieces; // FIX: pre-shift mask
            for to in bb_iter(push1) { add_pawn_move(to + 10, to, us, &mut moves); }
            for to in bb_iter(push2) { moves.push((to + 20, to, None)); }
            // FIX: split loops — OR combination loses moves when two pawns attack the same square
            for to in bb_iter(cap_r) { add_pawn_move(to + 9, to, us, &mut moves); }
            for to in bb_iter(cap_l) { add_pawn_move(to + 11, to, us, &mut moves); }
            if let Some(ep) = self.ep_square {
                let attackers = ((1u128 << ep << 11) & not_file_a() | (1u128 << ep << 9) & not_file_j()) & pawns;
                for from in bb_iter(attackers) { moves.push((from, ep as u32, None)); }
            }
        }

        for from in bb_iter(self.pieces[us][KNIGHT]) { for to in bb_iter(knight_attacks(from) & !our_pieces) { moves.push((from, to, None)); } }
        for from in bb_iter(self.pieces[us][BISHOP]) { for to in bb_iter(bishop_attacks(from, occ) & !our_pieces) { moves.push((from, to, None)); } }
        for from in bb_iter(self.pieces[us][ROOK]) { for to in bb_iter(rook_attacks(from, occ) & !our_pieces) { moves.push((from, to, None)); } }
        for from in bb_iter(self.pieces[us][QUEEN]) { for to in bb_iter(queen_attacks(from, occ) & !our_pieces) { moves.push((from, to, None)); } }
        for from in bb_iter(self.pieces[us][ARCH]) { for to in bb_iter(archbishop_attacks(from, occ) & !our_pieces) { moves.push((from, to, None)); } }
        for from in bb_iter(self.pieces[us][CHANC]) { for to in bb_iter(chancellor_attacks(from, occ) & !our_pieces) { moves.push((from, to, None)); } }
        for from in bb_iter(self.pieces[us][KING]) { for to in bb_iter(king_attacks(from) & !our_pieces) { moves.push((from, to, None)); } }
        self.gen_castling(&mut moves);
        moves
    }

    fn gen_castling(&self, moves: &mut Vec<(u32, u32, Option<usize>)>) {
        // Castling in Capablanca Chess (10×8):
        //   Kingside: king f(5)→i(8) +3 squares, rook j(9)→h(7)
        //     - empty: g(6), h(7), i(8)
        //     - king doesn't pass through check: g(6), h(7), i(8)
        //   Queenside: king f(5)→c(2) -3 squares, rook a(0)→d(3)
        //     - empty: b(1), c(2), d(3), e(4)
        //     - king doesn't pass through check: e(4), d(3), c(2)
        let us = self.side; let occ = self.occupancy(); let opp_att = self.attacks_by(1 - us);
        let back_rank = if us == 0 { 0u32 } else { 7u32 };
        let b = back_rank * 10;
        let king_sq = b + 5;
        if self.pieces[us][KING] & (1u128 << king_sq) == 0 { return; }
        if opp_att & (1u128 << king_sq) != 0 { return; }

        // ── Kingside: king f(5)→i(8), rook j(9)→h(7) ───────────────────────
        if self.castling & (1 << (us * 2)) != 0 {
            let must_empty = (1u128 << (b+6)) | (1u128 << (b+7)) | (1u128 << (b+8));
            let king_path  = (1u128 << (b+6)) | (1u128 << (b+7)) | (1u128 << (b+8));
            let rook_ok = self.pieces[us][ROOK] & (1u128 << (b+9)) != 0;
            if occ & must_empty == 0 && rook_ok && opp_att & king_path == 0 {
                moves.push((king_sq, b + 8, None));
            }
        }

        // ── Queenside: king f(5)→c(2), rook a(0)→d(3) ──────────────────────
        if self.castling & (1 << (us * 2 + 1)) != 0 {
            let must_empty = (1u128 << (b+1)) | (1u128 << (b+2)) | (1u128 << (b+3)) | (1u128 << (b+4));
            let king_path  = (1u128 << (b+4)) | (1u128 << (b+3)) | (1u128 << (b+2));
            let rook_ok = self.pieces[us][ROOK] & (1u128 << (b+0)) != 0;
            if occ & must_empty == 0 && rook_ok && opp_att & king_path == 0 {
                moves.push((king_sq, b + 2, None));
            }
        }
    }

    fn gen_legal(&self) -> Vec<(u32, u32, Option<usize>)> {
        self.gen_pseudo_legal().into_iter().filter(|&(f, t, p)| self.move_is_legal(f, t, p)).collect()
    }

    #[cfg(test)]
    fn gen_legal_slow(&self) -> Vec<(u32, u32, Option<usize>)> {
        self.gen_pseudo_legal().into_iter().filter(|&(f, t, p)| {
            let mut b = self.clone(); b.apply_move(f, t, p); !b.in_check_slow(self.side)
        }).collect()
    }

    fn apply_move(&mut self, from: u32, to: u32, promo: Option<usize>) {
        let us = self.side; let them = 1 - us;
        let from_bb = 1u128 << from; let to_bb = 1u128 << to;
        // FIX: compute capture BEFORE clearing pieces[them], otherwise the info is already lost
        let is_capture = self.all_pieces(them) & to_bb != 0;
        let mut moving_piece = PAWN;
        for p in 0..8 { if self.pieces[us][p] & from_bb != 0 { moving_piece = p; break; } }
        for p in 0..8 { self.pieces[them][p] &= !to_bb; }
        if moving_piece == PAWN {
            if let Some(ep) = self.ep_square { if to == ep as u32 { self.pieces[them][PAWN] &= !(1u128 << (if us == 0 { to - 10 } else { to + 10 })); } }
        }
        self.pieces[us][moving_piece] &= !from_bb; self.pieces[us][moving_piece] |= to_bb;
        if moving_piece == PAWN {
            let promo_rank = if us == 0 { 7 } else { 0 };
            if to / 10 == promo_rank { self.pieces[us][PAWN] &= !to_bb; self.pieces[us][promo.unwrap_or(QUEEN)] |= to_bb; }
        }
        if moving_piece == KING {
            let back = if us == 0 { 0u32 } else { 70u32 };
            if from == back + 5 {
                // Kingside: king f(5)→i(8), rook j(9)→h(7)
                if to == back + 8 {
                    self.pieces[us][ROOK] &= !(1u128 << (back + 9));
                    self.pieces[us][ROOK] |=   1u128 << (back + 7);
                }
                // Queenside: king f(5)→c(2), rook a(0)→d(3)
                else if to == back + 2 {
                    self.pieces[us][ROOK] &= !(1u128 << (back + 0));
                    self.pieces[us][ROOK] |=   1u128 << (back + 3);
                }
            }
            self.castling &= !(3 << (us * 2));
        }
        // FIX: castling bits must match gen_castling:
        //   bit (us*2)   = kingside  → rook at sq 9 (white) / 79 (black)
        //   bit (us*2+1) = queenside → rook at sq 0 (white) / 70 (black)
        let rook_sqs = [(9u32, 0u8), (0, 1), (79, 2), (70, 3)];
        for (sq, bit) in rook_sqs { if from == sq as u32 || to == sq as u32 { self.castling &= !(1 << bit); } }
        self.ep_square = None;
        if moving_piece == PAWN {
            if us == 0 && from + 20 == to { self.ep_square = Some((from + 10) as u8); }
            else if us == 1 && from == to + 20 { self.ep_square = Some((to + 10) as u8); }
        }
        self.halfmove_clock = if moving_piece == PAWN || is_capture { 0 } else { self.halfmove_clock + 1 };
        if us == 1 { self.fullmove += 1; }
        self.side = them;
    }

    /// Checks for insufficient mating material.
    ///
    /// In Capablanca Chess a draw by material occurs when neither side
    /// can deliver checkmate even with the worst play from the opponent.
    ///
    /// Pieces that can ALWAYS deliver mate (not a draw):
    ///   Pawn, Rook, Queen, Archbishop (Bishop+Knight), Chancellor (Rook+Knight)
    ///
    /// Insufficient material cases:
    ///   K vs K
    ///   K+N vs K
    ///   K+B vs K
    ///   K+N vs K+N
    ///   K+N vs K+B
    ///   K+B vs K+B  (any colors — one bishop each)
    ///   K+N+N vs K  (two knights cannot force checkmate)
    ///
    /// NOT a draw (mate is possible):
    ///   K+Archbishop vs K  — arch combines bishop and knight moves, mate is real
    ///   K+Chancellor vs K  — trivial mate
    ///   K+Rook vs K        — trivial mate
    ///   K+Queen vs K       — trivial mate
    ///   Any pawn           — can promote
    fn is_insufficient_material(&self) -> bool {
        for c in 0..2 {
            // If there are pawns, rooks, queens, archbishops or chancellors — mate is possible
            if self.pieces[c][PAWN]  != 0 { return false; }
            if self.pieces[c][ROOK]  != 0 { return false; }
            if self.pieces[c][QUEEN] != 0 { return false; }
            if self.pieces[c][ARCH]  != 0 { return false; } // Archbishop can deliver mate
            if self.pieces[c][CHANC] != 0 { return false; } // Chancellor can deliver mate
        }

        // Only kings + minor pieces (bishops and knights)
        let w_knights = self.pieces[0][KNIGHT].count_ones();
        let w_bishops = self.pieces[0][BISHOP].count_ones();
        let b_knights = self.pieces[1][KNIGHT].count_ones();
        let b_bishops = self.pieces[1][BISHOP].count_ones();
        let w_minor = w_knights + w_bishops;
        let b_minor = b_knights + b_bishops;

        match (w_minor, b_minor) {
            // K vs K
            (0, 0) => true,
            // K+1 vs K  or  K vs K+1
            (1, 0) | (0, 1) => true,
            // K+N+N vs K — two knights cannot force mate without assistance
            (2, 0) if w_knights == 2 => true,
            (0, 2) if b_knights == 2 => true,
            // K+B+B vs K with both bishops on the SAME square-colour — they cover
            // only one colour complex, the bare king hides on the other → draw.
            // (Opposite-colour bishops CAN mate, so they fall through to `false`.)
            (2, 0) if w_bishops == 2 && bishops_same_color(self.pieces[0][BISHOP]) => true,
            (0, 2) if b_bishops == 2 && bishops_same_color(self.pieces[1][BISHOP]) => true,
            // K+1 vs K+1 — bishops and knights can't mate each other
            (1, 1) => true,
            // Everything else — mate is theoretically possible
            _ => false,
        }
    }

    fn material_balance(&self) -> i32 {
        // Standard weights + Capablanca pieces
        const WEIGHTS: [i32; 8] = [
            1,   // PAWN
            3,   // KNIGHT
            3,   // BISHOP
            5,   // ROOK
            9,   // QUEEN
            8,   // ARCH (Archbishop = Bishop + Knight)
            10,  // CHANC (Chancellor = Rook + Knight)
            0,   // KING
        ];
        let mut score = 0i32;
        for p in 0..8 {
            score += self.pieces[0][p].count_ones() as i32 * WEIGHTS[p];
            score -= self.pieces[1][p].count_ones() as i32 * WEIGHTS[p];
        }
        score
    }

    /// Converts a move to a policy-vector index in CANONICAL coordinates.
    /// When side=1 from/to are vertically flipped before encoding.
    /// This guarantees the network's policy uses one coordinate system
    /// regardless of side.
    fn move_to_idx(from: u32, to: u32, promo: Option<usize>, side: usize) -> usize {
        let (f, t) = if side == 1 { (flip_sq(from), flip_sq(to)) } else { (from, to) };
        match promo {
            None => (f * 80 + t) as usize,
            Some(p) => {
                let pi = match p { QUEEN => 0, ROOK => 1, BISHOP => 2, KNIGHT => 3, ARCH => 4, CHANC => 5, _ => 0 };
                // Include file_from to distinguish two pawns on adjacent files
                // that can both move/capture to the same promotion square.
                // base: 0..=99 (10 × 10 files).
                // Max index: 6400 + 99*6 + 5 = 6999 → POLICY_SIZE = 7000.
                let base = ((f % 10) * 10 + (t % 10)) as usize;
                6400 + base * 6 + pi
            }
        }
    }
}

/// True if every bishop in `bb` stands on the same square colour (all light or all
/// dark). Square colour for the 10-wide board = (rank + file) parity, rank = sq/10,
/// file = sq%10. Empty / single-bishop sets trivially count as "same colour".
fn bishops_same_color(bb: BB) -> bool {
    let mut light = 0u32;
    let mut dark = 0u32;
    for sq in bb_iter(bb) {
        if ((sq / 10 + sq % 10) & 1) == 0 { dark += 1; } else { light += 1; }
    }
    light == 0 || dark == 0
}

fn add_pawn_move(from: u32, to: u32, us: usize, moves: &mut Vec<(u32, u32, Option<usize>)>) {
    if to / 10 == (if us == 0 { 7 } else { 0 }) {
        for p in [QUEEN, ROOK, BISHOP, KNIGHT, ARCH, CHANC] { moves.push((from, to, Some(p))); }
    } else { moves.push((from, to, None)); }
}

fn bb_iter(mut bb: BB) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || { if bb == 0 { None } else { let sq = bb.trailing_zeros(); bb &= bb - 1; Some(sq) } })
}

/// Vertical flip of a square: rank r → rank (7-r), file preserved.
/// For canonical input form: black moves are converted to a position "as if white were moving",
/// so the network always sees the board from the side to move (LC0 board.Mirror()).
#[inline]
fn flip_sq(sq: u32) -> u32 { (7 - sq / 10) * 10 + (sq % 10) }

/// Flip all bits in a bitboard.
fn flip_bb(bb: BB) -> BB {
    let mut out: BB = 0;
    for r in 0..8u32 { out |= ((bb >> (10 * r)) & 0x3FF) << (10 * (7 - r)); }
    out
}

// ─── HISTORY PLANES (LC0 encoder.cc) ────────────────────────────────────────
// The network sees not only the current position but also 7 previous → 8 total.
// This provides a critical signal: "what just moved" (attacking piece,
// whether defense is under threat), repetitions visible directly (no special plan),
// overall positional dynamics.
//
// Plane layout (total 139 = 8*17 + 3):
//   per history slot h ∈ 0..8 (newest=0):
//     h*17 + 0..7   OUR pieces (P,N,B,R,Q,A,C,K) [canonical-flipped if side=1]
//     h*17 + 8..15  THEIR pieces
//     h*17 + 16     repetition flag (1.0 if this position is a repetition)
//   136  castling (4 zones × 20 squares) — current position only
//   137  halfmove / 100
//   138  all-ones (LC0 edge-detection)
pub const HISTORY_LEN: usize = 8;
pub const PLANES_PER_BOARD: usize = 17;  // 8 ours + 8 theirs + 1 rep
pub const META_PLANES: usize = 3;        // castling + halfmove + ones
pub const TOTAL_INPUT_PLANES: usize = HISTORY_LEN * PLANES_PER_BOARD + META_PLANES;  // 139

/// Encode position history into a canonical plane for the NN.
/// history[0] = current position (most recent); history[i] = i moves ago.
/// Empty slots (if history is short) — filled with zeros.
/// `current_side` determines the canonical flip of ALL positions (flip relative to
/// the side moving in the CURRENT position, so "ours" is always at the bottom).
/// `rep_flags[i]` = whether position i is a repetition.
fn boards_to_tensor(history: &[Board], rep_flags: &[bool],
                    current_side: usize, halfmove: u32, castling: u8) -> Vec<f32> {
    let mut out = Vec::new();
    boards_to_tensor_into(&mut out, history, rep_flags, current_side, halfmove, castling);
    out
}

/// Same encoding as `boards_to_tensor`, but appends one position's planes
/// directly onto `out` (a reusable batch buffer) instead of allocating a fresh
/// Vec + memcpy per leaf. Hot path: `collect_leaves_into_buf`.
fn boards_to_tensor_into(out: &mut Vec<f32>, history: &[Board], rep_flags: &[bool],
                         current_side: usize, halfmove: u32, castling: u8) {
    let base0 = out.len();
    out.resize(base0 + TOTAL_INPUT_PLANES * 80, 0.0);
    boards_to_tensor_slice(&mut out[base0..], history, rep_flags, current_side, halfmove, castling);
}

/// `t` должен быть заранее обнулён: пишутся только ненулевые значения.
fn boards_to_tensor_slice(t: &mut [f32], history: &[Board], rep_flags: &[bool],
                          current_side: usize, halfmove: u32, castling: u8) {
    let t = &mut t[..TOTAL_INPUT_PLANES * 80];
    let do_flip = current_side == 1;

    for h in 0..HISTORY_LEN {
        if h >= history.len() { break; }
        let board = &history[h];
        // Canonical our/their mapping: "ours" in the plane is the side
        // moving in the CURRENT (newest) position. For historical positions
        // (where the state may differ) we use the same definition.
        let us = current_side;
        let them = 1 - us;
        let base = h * PLANES_PER_BOARD;
        for p in 0..8 {
            let our_bb = if do_flip { flip_bb(board.pieces[us][p]) } else { board.pieces[us][p] };
            let their_bb = if do_flip { flip_bb(board.pieces[them][p]) } else { board.pieces[them][p] };
            for sq in bb_iter(our_bb)   { t[(base + p) * 80 + sq as usize] = 1.0; }
            for sq in bb_iter(their_bb) { t[(base + 8 + p) * 80 + sq as usize] = 1.0; }
        }
        if rep_flags.get(h).copied().unwrap_or(false) {
            for i in 0..80 { t[(base + 16) * 80 + i] = 1.0; }
        }
    }

    // Meta: castling, halfmove, all-ones — current position only
    let us = current_side;
    let bit_order: [u32; 4] = if us == 0 { [0, 1, 2, 3] } else { [2, 3, 0, 1] };
    for (zone, &bit) in bit_order.iter().enumerate() {
        let val = ((castling >> bit) & 1) as f32;
        let base = (HISTORY_LEN * PLANES_PER_BOARD) * 80 + zone * 20;
        for i in 0..20 { t[base + i] = val; }
    }
    let hm = (halfmove as f32 / 100.0).min(1.0);
    let hm_base = (HISTORY_LEN * PLANES_PER_BOARD + 1) * 80;
    for i in 0..80 { t[hm_base + i] = hm; }
    let ones_base = (HISTORY_LEN * PLANES_PER_BOARD + 2) * 80;
    for i in 0..80 { t[ones_base + i] = 1.0; }
}

// FIX: cache legal moves — for one position they are computed only once.
// In generate_games each move called gen_legal() three times:
//   is_game_over() → gen_legal()
//   get_legal_moves_int() → gen_legal()
//   (inside MCTS copy + expand) → gen_legal()
// Cache is reset only on make_move_int().
#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct CapablancaEngine {
    board: Board,
    legal_cache: Option<Vec<(u32, u32, Option<usize>)>>,
    position_history: Vec<u64>,
    // board_history: snapshot of the last HISTORY_LEN boards INCLUDING the current one.
    // board_history[0] = current position, board_history[1] = one move back, etc.
    // Used for history planes (LC0-style).
    board_history: Vec<Board>,
}

impl CapablancaEngine {
    fn ensure_legal_cache(&mut self) {
        if self.legal_cache.is_none() {
            self.legal_cache = Some(self.board.gen_legal());
        }
    }

    /// Returns true if the position in board_history[i] is a repetition
    /// (hash appears at least once more in position_history up to that point).
    /// For history planes — gives the network a repetition signal per slot.
    fn rep_flags(&self) -> Vec<bool> {
        self.board_history.iter().map(|b| {
            let h = compute_board_hash(b);
            // How many times this position appeared in total in game_history.
            // If > 1 — repetition. (Current position is also in position_history.)
            let count = self.position_history.iter().filter(|&&x| x == h).count();
            count > 1
        }).collect()
    }
}

#[pymethods]
impl CapablancaEngine {
    #[new] pub fn new() -> Self {
        let board = Board::start();
        let h = compute_board_hash(&board);
        CapablancaEngine {
            board: board.clone(),
            legal_cache: None,
            position_history: vec![h],
            board_history: vec![board],
        }
    }
    pub fn copy(&self) -> Self { self.clone() }
    pub fn side_to_move(&self) -> usize { self.board.side }
    pub fn is_check(&self) -> bool { self.board.in_check(self.board.side) }

    /// List of pieces on the board in RAW (non-canonical) coordinates.
    /// Returns Vec<(color, piece_type, square)>:
    ///   color: 0=white, 1=black
    ///   piece_type: PAWN=0, KNIGHT=1, BISHOP=2, ROOK=3, QUEEN=4, ARCH=5, CHANC=6, KING=7
    ///   square: 0..80, square = rank*10 + file
    /// Used by the GUI for rendering — needs RAW view, not canonical flipped form.
    pub fn get_pieces(&self) -> Vec<(usize, usize, u32)> {
        let mut out = Vec::with_capacity(40);
        for color in 0..2usize {
            for piece in 0..8usize {
                for sq in bb_iter(self.board.pieces[color][piece]) {
                    out.push((color, piece, sq));
                }
            }
        }
        out
    }

    /// Flat (TOTAL_INPUT_PLANES*80,) float32 array of the network input.
    ///
    /// History planes (LC0-style): the network sees the 8 most recent positions
    /// (newest first). Current = board_history[0], previous = board_history[1].
    ///
    /// Returns a NumPy array, not a Python list: the list form built 11120
    /// boxed floats per call (~230 us) and every caller immediately fed it to
    /// np.array(). `np.array(...)`/`np.asarray(...)` on the result still work.
    pub fn get_board_tensor<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        let reps = self.rep_flags();
        boards_to_tensor(
            &self.board_history,
            &reps,
            self.board.side,
            self.board.halfmove_clock,
            self.board.castling,
        ).into_pyarray(py)
    }

    pub fn get_legal_moves_int(&mut self) -> Vec<u32> {
        self.ensure_legal_cache();
        self.legal_cache.as_ref().unwrap().iter().map(|&(f, t, p)| {
            let p_val = match p { None => 0, Some(pr) => pr as u32 + 1 };
            (f << 10) | (t << 3) | p_val
        }).collect()
    }

    pub fn make_move_int(&mut self, m: u32) -> bool {
        let p_val = m & 0b111;
        let t = (m >> 3) & 0x7F;
        let f = (m >> 10) & 0x7F;
        let p = if p_val == 0 { None } else { Some((p_val - 1) as usize) };
        self.board.apply_move(f, t, p);
        self.legal_cache = None; // reset cache after move
        // Maintain position history for 3-fold repetition.
        // On irreversible move (capture/pawn) halfmove_clock=0 → old positions can't repeat.
        if self.board.halfmove_clock == 0 {
            self.position_history.clear();
        }
        self.position_history.push(compute_board_hash(&self.board));
        // board_history: push NEW current position to front, trim to HISTORY_LEN.
        // board_history[0] = current, [1] = previous, ...
        self.board_history.insert(0, self.board.clone());
        if self.board_history.len() > HISTORY_LEN {
            self.board_history.truncate(HISTORY_LEN);
        }
        true
    }

    pub fn move_int_to_policy_idx(&self, m: u32) -> Option<usize> {
        let p_val = m & 0b111;
        let t = (m >> 3) & 0x7F;
        let f = (m >> 10) & 0x7F;
        let p = if p_val == 0 { None } else { Some((p_val - 1) as usize) };
        // Canonical index: for black moves from/to are flipped.
        Some(Board::move_to_idx(f, t, p, self.board.side))
    }

    pub fn is_game_over(&mut self) -> bool {
        if self.board.halfmove_clock >= 100 { return true; }
        if self.board.is_insufficient_material() { return true; }
        // 3-fold: current position already in history (pushed in make_move_int + new()).
        let cur = compute_board_hash(&self.board);
        let repeats = self.position_history.iter().filter(|&&h| h == cur).count();
        if repeats >= 3 { return true; }
        self.ensure_legal_cache();
        self.legal_cache.as_ref().unwrap().is_empty()
    }

    /// Why the game is drawn, when it is: 0 stalemate, 1 the 50-move rule,
    /// 2 threefold repetition, 3 insufficient material, -1 not a draw (or the
    /// game is not over). The counters used to print every rule draw as
    /// "stalemate", which hid which rule actually fires.
    ///
    /// Order matters and matches is_game_over/game_result: no legal moves is
    /// decided first (a mate delivered by the 100th half-move still wins), then
    /// the clock, then material, then repetition.
    pub fn draw_reason(&mut self) -> i32 {
        self.ensure_legal_cache();
        if self.legal_cache.as_ref().unwrap().is_empty() {
            return if self.board.in_check(self.board.side) { -1 } else { 0 };
        }
        if self.board.halfmove_clock >= 100 { return 1; }
        if self.board.is_insufficient_material() { return 3; }
        let cur = compute_board_hash(&self.board);
        if self.position_history.iter().filter(|&&h| h == cur).count() >= 3 {
            return 2;
        }
        -1
    }

    /// Whether the material on the board can still deliver mate. Exposed so the
    /// rule can be checked against another engine instead of trusted.
    pub fn insufficient_material(&self) -> bool {
        self.board.is_insufficient_material()
    }

    pub fn game_result(&mut self) -> f32 {
        // Checkmate/stalemate FIRST: a mate delivered by the move that brings
        // the halfmove clock to 100 still wins (FIDE 50-move rule yields to
        // mate). This also matches SingleMcts::expand(), which scores the same
        // position as ±1 — checking the clock first mislabeled it a draw.
        self.ensure_legal_cache();
        if self.legal_cache.as_ref().unwrap().is_empty() {
            if self.board.in_check(self.board.side) {
                return if self.board.side == 0 { -1.0 } else { 1.0 };
            }
            return 0.0; // Stalemate
        }
        if self.board.halfmove_clock >= 100 { return 0.0; }
        if self.board.is_insufficient_material() { return 0.0; }
        // 3-fold repetition = draw
        let cur = compute_board_hash(&self.board);
        let repeats = self.position_history.iter().filter(|&&h| h == cur).count();
        if repeats >= 3 { return 0.0; }
        0.0
    }

    /// Early adjudication result by material.
    ///
    /// Returns:
    ///   ±1.0 — decisive advantage (≥8 points): one side has a major piece
    ///          the opponent lacks. Counted as a win.
    ///   ±0.5 — moderate advantage (4-7 points): likely win, but not guaranteed.
    ///    0.0 — approximate equality (≤ 3 points).
    ///
    /// 8-point threshold chosen for Capablanca: archbishop worth ~8, chancellor ~10.
    /// If one side has arch/chanc/queen and the other doesn't — advantage is decisive.
    pub fn material_result(&self) -> f32 {
        let balance = self.board.material_balance();
        if balance >= 8  { return  1.0; }
        if balance <= -8 { return -1.0; }
        if balance > 3  { return  0.5; }
        if balance < -3 { return -0.5; }
        0.0
    }

    /// Adjudicate a clearly-decided game early to save the timeout tail and give
    /// cleaner value targets (Lc0 TournamentManager::Adjudicate style). Returns
    /// the result from WHITE's POV (+1 white wins / -1 black wins), or None if the
    /// position isn't safely decisive. Conservative thresholds — only call it when
    /// the position is settled, so we never mislabel a still-tactical game:
    ///   - material balance ≥ 8 pawn-equivalents (an Archbishop / Rook+ up)
    ///   - ≥ 20 ply (10 moves) with no capture or pawn move (halfmove_clock)
    ///   - ≥ 15 full moves played (out of the opening)
    /// Gated opt-in on the Python side (Config.adjudicate); not used unless enabled.
    pub fn adjudication_result(&self) -> Option<f32> {
        let balance = self.board.material_balance();   // + = white ahead
        if balance.abs() >= 8
            && self.board.halfmove_clock >= 20
            && self.board.fullmove >= 15 {
            Some(if balance > 0 { 1.0 } else { -1.0 })
        } else {
            None
        }
    }

    /// 64-bit hash of the current position: pieces + side + castling + en-passant.
    /// Excludes the halfmove clock, so it is a pure transposition key — two
    /// positions reached by different move orders share the same hash.
    pub fn position_hash(&self) -> u64 {
        compute_board_hash(&self.board)
    }
}

// MODULE REGISTRATION WITH EXPLICIT NAME
/// Verdict of the insufficient-material rule on an ARBITRARY material setup.
///
/// The engine can only reach positions by playing moves from the start, so the
/// rule was untestable on endgames it never walks into (a lone archbishop, three
/// same-coloured bishops). This takes the pieces directly — `(piece, square)`
/// pairs, square = rank*10 + file — and runs the very same code the game uses,
/// so what is checked here is the rule itself, not a copy of it.
#[pyfunction]
fn insufficient_material_of(white: Vec<(usize, u32)>,
                            black: Vec<(usize, u32)>) -> PyResult<bool> {
    let mut b = Board { pieces: [[0; 8]; 2], side: 0, castling: 0,
                        ep_square: None, halfmove_clock: 0, fullmove: 1 };
    for (c, list) in [(0usize, &white), (1usize, &black)] {
        for &(piece, sq) in list.iter() {
            if piece >= 8 || sq >= 80 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    format!("фигура {} на поле {} вне доски", piece, sq)));
            }
            b.pieces[c][piece] |= 1u128 << sq;
        }
    }

    Ok(b.is_insufficient_material())
}

#[pymodule(name = "capablanca_engine")]
fn capablanca_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(insufficient_material_of, m)?)?;
    m.add_class::<CapablancaEngine>()?;
    m.add_class::<RustMCTS>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_policy_indices_no_collision() {
        let mut seen = std::collections::HashMap::new();
        let _board = Board::start();
        let promos = [QUEEN, ROOK, BISHOP, KNIGHT, ARCH, CHANC];
        for from_file in 0u32..10 {
            for to_file in from_file.saturating_sub(1)..=(from_file+1).min(9) {
                for &p in &promos {
                    let from_sq = 6 * 10 + from_file;
                    let to_sq   = 7 * 10 + to_file;
                    let idx = Board::move_to_idx(from_sq, to_sq, Some(p), 0);
                    assert!(idx < 7000, "idx={idx} >= POLICY_SIZE=7000 for promo {p}");
                    let key = (from_sq, to_sq, p);
                    if let Some(prev) = seen.insert(idx, key) {
                        panic!("Collision at idx={idx}: {:?} vs {:?}", prev, key);
                    }
                }
            }
        }
        for f in 0u32..80 {
            for t in 0u32..80 {
                if f == t { continue; }
                let idx = Board::move_to_idx(f, t, None, 0);
                assert!(idx < 6400, "Normal move idx={idx} >= 6400, from={f} to={t}");
            }
        }
        println!("✅ policy indices: no collisions, all within POLICY_SIZE=7000");
    }

    #[test]
    fn test_canonical_flip_symmetry() {
        // Any black move in canonical coordinates must have
        // THE SAME index as the symmetric white move.
        // Example: white e2e4 = black e7e5 in canonical form.
        let promos = [QUEEN, ROOK, BISHOP, KNIGHT, ARCH, CHANC];
        for from_file in 0u32..10 {
            for to_file in 0u32..10 {
                for from_rank in 0u32..8 {
                    for to_rank in 0u32..8 {
                        let from_w = from_rank * 10 + from_file;
                        let to_w   = to_rank   * 10 + to_file;
                        // Symmetric move for black: same move on the flipped board
                        let from_b = (7 - from_rank) * 10 + from_file;
                        let to_b   = (7 - to_rank)   * 10 + to_file;
                        assert_eq!(
                            Board::move_to_idx(from_w, to_w, None, 0),
                            Board::move_to_idx(from_b, to_b, None, 1),
                            "white {from_w}→{to_w} should map to same idx as black {from_b}→{to_b}"
                        );
                        for &p in &promos {
                            assert_eq!(
                                Board::move_to_idx(from_w, to_w, Some(p), 0),
                                Board::move_to_idx(from_b, to_b, Some(p), 1),
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_boards_to_tensor_canonical() {
        // Canonical form: starting position for white and black must match
        // in the first 8 piece-planes (OUR pieces always on bottom rank).
        let b_white = Board::start();
        let mut b_black = Board::start();
        b_black.side = 1;
        let t_w = boards_to_tensor(&[b_white.clone()], &[false], 0, 0, 0b1111);
        let t_b = boards_to_tensor(&[b_black.clone()], &[false], 1, 0, 0b1111);
        for plane in 0..8 {
            for sq in 0..80 {
                assert_eq!(t_w[plane * 80 + sq], t_b[plane * 80 + sq],
                    "OUR plane {plane} sq {sq} mismatch w={} b={}",
                    t_w[plane * 80 + sq], t_b[plane * 80 + sq]);
            }
        }
        // Tensor size = TOTAL_INPUT_PLANES * 80
        assert_eq!(t_w.len(), TOTAL_INPUT_PLANES * 80);
    }

    #[test]
    fn test_history_planes_layout() {
        // 8 history slots + 3 meta = 139 planes (for 17 planes per board)
        assert_eq!(TOTAL_INPUT_PLANES, HISTORY_LEN * PLANES_PER_BOARD + META_PLANES);
        assert_eq!(TOTAL_INPUT_PLANES, 139);
    }

    #[test]
    fn test_root_is_not_repetition() {
        // CRITICAL regression test:
        // On first root expand — position_history contains root_hash (single entry).
        // rep_count_at_leaf(root, root_board) MUST return 1 (history only),
        // not 2 — otherwise root is marked as 2-fold terminal → MCTS doesn't work.
        let mcts = SingleMcts::new(Board::start());
        let root = mcts.root;
        let count = mcts.rep_count_at_leaf(root, &mcts.root_board);
        assert_eq!(count, 1, "root should not be counted as repetition on first expand");
        assert!(!mcts.is_repetition_at_leaf(root, &mcts.root_board),
                "root should not be a 2-fold terminal");
    }

    #[test]
    fn test_game_history_reaches_the_search_tree() {
        // RustMCTS used to start every tree with position_history = [root_hash],
        // so a tree built mid-game was blind to positions already played: eval /
        // FSF / lagged play could not see a line repeating into a draw.
        let start = Board::start();
        let start_hash = SingleMcts::board_hash(&start);
        let mut other = Board::start();
        other.apply_move(1, 22, None);           // Nb1-c3
        let other_hash = SingleMcts::board_hash(&other);

        // Game history: startpos, then a position that also sits in the tree.
        let mcts = SingleMcts::new_with_history(
            start.clone(), vec![start.clone()], vec![start_hash, other_hash]);
        assert_eq!(mcts.position_history, vec![start_hash, other_hash],
            "the engine's game history must be carried into the tree");

        // A non-root node landing on `other` repeats it once from the game
        // before the root: by the rules that is not a draw yet (lc0 too).
        let mut m = mcts;
        let child = m.arena.add(MctsNode::new(1 << 10, 0.5, 1, Some(m.root)));
        assert_eq!(m.rep_count_at_leaf(child, &other), 2);
        assert!(!m.is_repetition_at_leaf(child, &other),
            "a single repeat of a pre-root position is not a draw");
        // A third occurrence is.
        let mut m3 = SingleMcts::new_with_history(
            start.clone(), vec![start.clone()], vec![other_hash, start_hash, other_hash]);
        let c3 = m3.arena.add(MctsNode::new(1 << 10, 0.5, 1, Some(m3.root)));
        assert!(m3.is_repetition_at_leaf(c3, &other));
        // A repeat of the root itself inside the tree is a 2-fold draw.
        let c1 = m.arena.add(MctsNode::new(1 << 10, 0.5, 1, Some(m.root)));
        let c2 = m.arena.add(MctsNode::new(2 << 10, 0.5, 1, Some(c1)));
        assert!(m.is_repetition_at_leaf(c2, &start),
            "returning to the root inside the search is a 2-fold draw");

        // ...but a root that already repeated once is NOT a terminal draw: it
        // still has to expand and produce a move (3-fold is `is_over`'s job).
        let root_repeat = SingleMcts::new_with_history(
            start.clone(), vec![start.clone()], vec![start_hash, start_hash]);
        assert_eq!(root_repeat.rep_count_at_leaf(root_repeat.root, &start), 2);
        assert!(!root_repeat.is_repetition_at_leaf(root_repeat.root, &start),
            "root must never expand as a 2-fold terminal — that empties the policy");
    }

    #[test]
    fn test_fast_movegen_matches_slow() {
        // Случайные партии: быстрые лучи, in_check и gen_legal обязаны совпасть
        // с пошаговыми эталонами, включая порядок ходов (от него зависит
        // сортировка детей при равных приорах).
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut positions = 0;
        for _game in 0..300 {
            let mut b = Board::start();
            for _ply in 0..160 {
                let occ = b.occupancy();
                for sq in 0..80u32 {
                    assert_eq!(bishop_attacks(sq, occ), bishop_attacks_slow(sq, occ));
                    assert_eq!(rook_attacks(sq, occ), rook_attacks_slow(sq, occ));
                }
                for c in 0..2 { assert_eq!(b.in_check(c), b.in_check_slow(c)); }
                let legal = b.gen_legal();
                assert_eq!(legal, b.gen_legal_slow());
                positions += 1;
                if legal.is_empty() { break; }
                let k = (xorshift64(&mut rng) * legal.len() as f64) as usize % legal.len();
                let (f, t, p) = legal[k];
                b.apply_move(f, t, p);
            }
        }
        // Флип плоскостей: быстрый сдвиг рядов против поклеточного.
        for _ in 0..10000 {
            let bb = ((xorshift64(&mut rng).to_bits() as u128) << 64 | xorshift64(&mut rng).to_bits() as u128) & BOARD_MASK;
            let mut slow: BB = 0;
            for sq in bb_iter(bb) { slow |= 1u128 << flip_sq(sq); }
            assert_eq!(flip_bb(bb), slow);
        }
        assert!(positions > 10000);
    }

    #[test]
    fn test_startpos_legal_moves() {
        let board = Board::start();
        let legal = board.gen_legal();
        // In Capablanca starting position: 10 pawn moves + 4 knight moves + 4 archbishop/chancellor moves
        // Exact count depends on rules, but should be > 20
        assert!(legal.len() >= 20, "Too few legal moves at startpos: {}", legal.len());
        assert!(legal.len() <= 50, "Too many legal moves at startpos: {}", legal.len());
        println!("Legal moves at start: {}", legal.len());
    }

    #[test]
    fn test_board_hash_unique() {
        let b1 = Board::start();
        let mut b2 = Board::start();
        b2.apply_move(1, 22, None);
        let h1 = SingleMcts::board_hash(&b1);
        let h2 = SingleMcts::board_hash(&b2);
        assert_ne!(h1, h2, "Different positions must have different hashes");
    }

    #[test]
    fn test_insufficient_material() {
        // Helper function: creates empty board with kings only
        fn kings_only() -> Board {
            let mut b = Board { pieces: [[0; 8]; 2], side: 0, castling: 0,
                ep_square: None, halfmove_clock: 0, fullmove: 1 };
                b.pieces[0][KING] = 1u128 << 5;   // white king f1
                b.pieces[1][KING] = 1u128 << 75;  // black king f8
                b
        }

        // K vs K — draw
        let b = kings_only();
        assert!(b.is_insufficient_material(), "K vs K must be draw");

        // K+Knight vs K — draw
        let mut b = kings_only();
        b.pieces[0][KNIGHT] = 1u128 << 1;
        assert!(b.is_insufficient_material(), "K+N vs K must be draw");

        // K+Bishop vs K — draw
        let mut b = kings_only();
        b.pieces[0][BISHOP] = 1u128 << 3;
        assert!(b.is_insufficient_material(), "K+B vs K must be draw");

        // K+2 Knights vs K — draw (forced mate impossible)
        let mut b = kings_only();
        b.pieces[0][KNIGHT] = (1u128 << 1) | (1u128 << 8);
        assert!(b.is_insufficient_material(), "K+N+N vs K must be draw");

        // K+1 vs K+1 — draw
        let mut b = kings_only();
        b.pieces[0][KNIGHT] = 1u128 << 1;
        b.pieces[1][BISHOP] = 1u128 << 66;
        assert!(b.is_insufficient_material(), "K+N vs K+B must be draw");

        // K+Archbishop vs K — NOT a draw
        let mut b = kings_only();
        b.pieces[0][ARCH] = 1u128 << 2;
        assert!(!b.is_insufficient_material(), "K+A vs K must NOT be draw");

        // K+Chancellor vs K — NOT a draw
        let mut b = kings_only();
        b.pieces[0][CHANC] = 1u128 << 7;
        assert!(!b.is_insufficient_material(), "K+C vs K must NOT be draw");

        // K+Rook vs K — NOT a draw
        let mut b = kings_only();
        b.pieces[0][ROOK] = 1u128 << 0;
        assert!(!b.is_insufficient_material(), "K+R vs K must NOT be draw");

        // K+Pawn vs K — NOT a draw
        let mut b = kings_only();
        b.pieces[0][PAWN] = 1u128 << 10;
        assert!(!b.is_insufficient_material(), "K+P vs K must NOT be draw");

        // K+B+B (same colour, sq 2 & 4 both dark) vs K — draw
        let mut b = kings_only();
        b.pieces[0][BISHOP] = (1u128 << 2) | (1u128 << 4);
        assert!(b.is_insufficient_material(), "K+B+B same-colour vs K must be draw");

        // K+B+B (opposite colours, sq 2 dark & 3 light) vs K — NOT a draw
        let mut b = kings_only();
        b.pieces[0][BISHOP] = (1u128 << 2) | (1u128 << 3);
        assert!(!b.is_insufficient_material(), "K+B+B opposite-colour vs K must NOT be draw");

        println!("✅ insufficient material: all cases correct");
    }

    // ── Virtual loss semantics ───────────────────────────────────────────────
    // Convention check: node.wl is stored in the node's OWN side-to-move POV
    // (backup gives the leaf +value, the parent -value). select() scores a child
    // as `-child.q()` (negamax). Therefore a virtual loss — which must make an
    // in-flight node LESS attractive to the parent doing the selecting — has to
    // push `-child.q()` DOWN, i.e. push child.q() UP. If q() pushes the value the
    // other way, parallel selects pile onto the SAME in-flight node instead of
    // diverging, and the duplicate guard in collect_leaves drops them → the GPU
    // batch is under-filled (fewer unique leaves than parallel_sims).
    #[test]
    fn test_virtual_loss_makes_node_worse_for_parent() {
        let mut n = MctsNode::new(0, 0.5, 0, None);
        n.visits = 10;
        n.wl = 0.0; // neutral position
        let parent_view_no_vloss = -n.q();
        n.virtual_loss = VIRTUAL_LOSS_V;
        let parent_view_with_vloss = -n.q();
        println!(
            "parent view  no_vloss={parent_view_no_vloss}  with_vloss={parent_view_with_vloss}"
        );
        assert!(
            parent_view_with_vloss < parent_view_no_vloss,
            "virtual loss must make a node LESS attractive to its parent \
             (negamax: parent sees -q). no_vloss={parent_view_no_vloss}, \
             with_vloss={parent_view_with_vloss}"
        );
    }

    #[test]
    fn test_virtual_loss_repels_selection() {
        // Build root with two otherwise-identical, heavily-visited, neutral,
        // UNEXPANDED leaf children A and B. With no virtual loss select() ties
        // and takes children[0] (=A). After a virtual loss on A, a correct
        // engine must steer the next select to B.
        let mut mcts = SingleMcts::new(Board::start());
        let root = mcts.root;
        // dummy distinct moves; values don't matter, only that A==B statistically
        let a = mcts.arena.add(MctsNode::new(1 << 10, 0.5, 1, Some(root)));
        let b = mcts.arena.add(MctsNode::new(2 << 10, 0.5, 1, Some(root)));
        for &ci in &[a, b] {
            let c = mcts.arena.get_mut(ci);
            c.visits = 1000;
            c.wl = 0.0;
        }
        {
            let r = mcts.arena.get_mut(root);
            r.children = vec![a, b];
            r.is_expanded = true;
            r.visits = 2000;
        }
        let picked_no_vloss = mcts.select().expect("select should return a leaf");
        assert_eq!(picked_no_vloss, a, "symmetric tie should take children[0]=A");

        // Simulate A's subtree being in-flight.
        mcts.apply_vloss(a, VIRTUAL_LOSS_V);
        let picked_with_vloss = mcts.select().expect("select should return a leaf");
        assert_eq!(
            picked_with_vloss, b,
            "after virtual loss on A, select must diverge to B (got A → vloss is not repelling)"
        );
    }

    #[test]
    fn test_bounds_survive_root_shift() {
        // After a root shift the old code erased every bounds-proven terminal and
        // never re-derived it, so the search forgot proven mates once per move.
        // Here the root is proven winning because its only child is a natural
        // terminal that loses; revalidate must hand those bounds back.
        let mut mcts = SingleMcts::new(Board::start());
        let root = mcts.root;
        let mate = mcts.arena.add(MctsNode::new(1 << 10, 1.0, 1, Some(root)));
        {
            let c = mcts.arena.get_mut(mate);
            c.is_terminal = true;
            c.terminal_kind = TERMINAL_KIND_NATURAL;
            c.lower = -1;              // child is lost for the side to move there
            c.upper = -1;
            c.visits = 1;
        }
        {
            let r = mcts.arena.get_mut(root);
            r.children = vec![mate];
            r.is_expanded = true;
            r.visits = 2;
            r.is_terminal = true;      // proven via bounds propagation
            r.terminal_kind = TERMINAL_KIND_NONE;
            r.lower = 1;
            r.upper = 1;
        }
        mcts.revalidate_after_root_shift();
        let r = mcts.arena.get(root);
        assert_eq!((r.lower, r.upper), (1, 1),
                   "proven bounds must be re-derived after a root shift");
        assert!(r.is_terminal, "the root is still a proven win");
    }

    #[test]
    fn test_select_considers_low_prior_proven_child() {
        // A proven-winning child (c.upper == -1 → child is losing → parent wins,
        // gets the +100 StickyEndgames boost) with a LOW prior sits AFTER higher-prior
        // unvisited children in the prior-sorted list. select() must still pick it.
        // The old early-exit (break after the first unvisited) skipped it entirely.
        let mut mcts = SingleMcts::new(Board::start());
        let root = mcts.root;
        let high = mcts.arena.add(MctsNode::new(1 << 10, 0.6, 1, Some(root))); // unvisited, top prior
        let mid  = mcts.arena.add(MctsNode::new(2 << 10, 0.3, 1, Some(root))); // unvisited
        let proven = mcts.arena.add(MctsNode::new(3 << 10, 0.1, 1, Some(root))); // visited, proven win
        {
            let p = mcts.arena.get_mut(proven);
            p.visits = 5;
            p.wl = 0.0;
            p.upper = -1; // proven losing for the child ⇒ winning for the parent
        }
        {
            let r = mcts.arena.get_mut(root);
            r.children = vec![high, mid, proven]; // already prior-desc sorted
            r.is_expanded = true;
            r.visits = 10;
        }
        let picked = mcts.select().expect("select should return a leaf");
        assert_eq!(
            picked, proven,
            "select must pick the proven-winning low-prior child, not a higher-prior unvisited one"
        );
    }

    // Independent reference: a knight/king move is legal iff the destination is
    // on-board AND the file delta matches the geometric offset (no wrap). Built
    // straight from (rank,file) arithmetic — no bitboard shifts — so it can't
    // share a bug with init_attack_tables.
    fn expected_attacks(sq: u32, deltas: &[(i32, i32)]) -> BB {
        let r = (sq / 10) as i32;
        let f = (sq % 10) as i32;
        let mut m: BB = 0;
        for &(dr, df) in deltas {
            let nr = r + dr;
            let nf = f + df;
            if (0..8).contains(&nr) && (0..10).contains(&nf) {
                m |= 1u128 << (nr * 10 + nf);
            }
        }
        m
    }

    #[test]
    fn test_knight_attacks_no_wrap() {
        let kd = [(2, 1), (2, -1), (-2, 1), (-2, -1),
                  (1, 2), (1, -2), (-1, 2), (-1, -2)];
        // Cover corners, both edge files, and centre.
        for &sq in &[0u32, 9, 70, 79, 5, 19, 40, 49, 44] {
            let got = knight_attacks(sq);
            let want = expected_attacks(sq, &kd);
            assert_eq!(got, want,
                "knight sq {} (file {}): got {:#x} want {:#x}", sq, sq % 10, got, want);
        }
        // Spot-check A1 corner explicitly: only B3(21) and C2(12).
        assert_eq!(knight_attacks(0), (1u128 << 21) | (1u128 << 12),
            "A1 knight must be exactly {{B3, C2}} — a wrap bug would add a J-file move");
    }

    #[test]
    fn test_king_attacks_no_wrap() {
        let kd = [(1, 0), (-1, 0), (0, 1), (0, -1),
                  (1, 1), (1, -1), (-1, 1), (-1, -1)];
        for &sq in &[0u32, 9, 70, 79, 5, 19, 40, 49, 44] {
            let got = king_attacks(sq);
            let want = expected_attacks(sq, &kd);
            assert_eq!(got, want,
                "king sq {} (file {}): got {:#x} want {:#x}", sq, sq % 10, got, want);
        }
    }

    #[test]
    fn test_adjudication_result() {
        // Not decisive enough / too early → None.
        let start = CapablancaEngine::new();
        assert_eq!(start.adjudication_result(), None, "startpos must not adjudicate");

        // White up a chancellor (+10), settled (halfmove 20), past opening (move 15).
        let mut eng = CapablancaEngine::new();
        eng.board.pieces = [[0; 8]; 2];
        eng.board.pieces[0][KING] = 1u128 << 5;
        eng.board.pieces[1][KING] = 1u128 << 75;
        eng.board.pieces[0][CHANC] = 1u128 << 40;   // white +10
        eng.board.halfmove_clock = 20;
        eng.board.fullmove = 15;
        assert_eq!(eng.adjudication_result(), Some(1.0), "white +chancellor settled → +1");

        // Same material edge but still tactical (halfmove too low) → None.
        eng.board.halfmove_clock = 5;
        assert_eq!(eng.adjudication_result(), None, "decisive but unsettled → None");

        // Black up a queen, settled → -1.
        let mut eb = CapablancaEngine::new();
        eb.board.pieces = [[0; 8]; 2];
        eb.board.pieces[0][KING] = 1u128 << 5;
        eb.board.pieces[1][KING] = 1u128 << 75;
        eb.board.pieces[1][QUEEN] = 1u128 << 40;    // black +9
        eb.board.halfmove_clock = 30;
        eb.board.fullmove = 25;
        assert_eq!(eb.adjudication_result(), Some(-1.0), "black +queen settled → -1");
    }

    #[test]
    fn test_double_push_sets_ep_to_skipped_square() {
        // The en-passant target is the SKIPPED square (rank the pawn passed over),
        // not the pawn's origin. Reviewer claimed black should be to+20 (origin) —
        // that is wrong; it must be the skipped square to+10.
        // White B2(11) -> B4(31): ep = B3(21).
        let mut bw = Board { pieces: [[0; 8]; 2], side: 0, castling: 0,
            ep_square: None, halfmove_clock: 0, fullmove: 1 };
        bw.pieces[0][PAWN] = 1u128 << 11;
        bw.apply_move(11, 31, None);
        assert_eq!(bw.ep_square, Some(21),
            "white double push B2->B4 must set ep=B3(21) (skipped square)");
        // Black B7(61) -> B5(41): ep = B6(51), NOT origin B7(61).
        let mut bb = Board { pieces: [[0; 8]; 2], side: 1, castling: 0,
            ep_square: None, halfmove_clock: 0, fullmove: 1 };
        bb.pieces[1][PAWN] = 1u128 << 61;
        bb.apply_move(61, 41, None);
        assert_eq!(bb.ep_square, Some(51),
            "black double push B7->B5 must set ep=B6(51) (skipped square), not origin 61");
    }

    #[test]
    fn test_dirichlet_gamma_no_nan_low_alpha() {
        // Claim: sample_gamma NaNs for alpha < 1/3 (Marsaglia-Tsang domain).
        // The reduction branch + .max(1e-15) guards must prevent that. Hammer the
        // low-alpha range actually used by self-play (dynamic_alpha = (10/n).max(0.1)).
        let mut rng: u64 = 0x1234_5678_9abc_def0;
        for &alpha in &[0.1_f64, 0.2, 0.3, 0.333, 0.5, 1.0] {
            for _ in 0..20_000 {
                let g = sample_gamma(alpha, &mut rng);
                assert!(g.is_finite() && g >= 0.0,
                    "sample_gamma({}) produced {}", alpha, g);
            }
        }
        // Full Dirichlet vector over many legal moves (small alpha) must be a
        // finite probability simplex.
        for n in [2usize, 20, 50, 100] {
            let alpha = (10.0 / n as f64).max(0.1);
            for _ in 0..2_000 {
                let v = dirichlet_noise(alpha, n, &mut rng);
                let s: f64 = v.iter().sum();
                assert!(v.iter().all(|x| x.is_finite() && *x >= 0.0),
                    "dirichlet n={} alpha={} has non-finite entry", n, alpha);
                assert!((s - 1.0).abs() < 1e-9,
                    "dirichlet n={} sums to {} not 1", n, s);
            }
        }
    }

    #[test]
    fn test_mate_beats_fifty_move_rule() {
        // Mate delivered on the move that brings the halfmove clock to 100
        // must still score as a win (matches expand()), not a 50-move draw.
        // Black king a8 mated by Ra1+Rb1 (b-file escape squares covered).
        let mut eng = CapablancaEngine::new();
        eng.board.pieces = [[0; 8]; 2];
        eng.board.pieces[1][KING] = 1u128 << 70;              // black Ka8
        eng.board.pieces[0][ROOK] = (1u128 << 0) | (1u128 << 1); // white Ra1, Rb1
        eng.board.pieces[0][KING] = 1u128 << 34;              // white Ke4
        eng.board.side = 1;
        eng.board.halfmove_clock = 100;
        eng.legal_cache = None;
        assert!(eng.is_game_over(), "mated position must be game over");
        assert_eq!(eng.game_result(), 1.0,
            "checkmate at halfmove 100 must be a WHITE WIN, not a 50-move draw");

        // Same clock, but not mate → 50-move draw.
        let mut draw = CapablancaEngine::new();
        draw.board.halfmove_clock = 100;
        draw.legal_cache = None;
        assert_eq!(draw.game_result(), 0.0, "quiet position at clock 100 is a draw");
    }

    #[test]
    fn test_en_passant_edge_files_both_colors() {
        // White pawn on J5 (file 9, rank 4 = sq 49) captures e.p. to I6 (sq 58)
        // when a black pawn just double-stepped I7->I5, ep square = I6 (58).
        let mut b = Board { pieces: [[0; 8]; 2], side: 0, castling: 0,
            ep_square: Some(58), halfmove_clock: 0, fullmove: 1 };
        b.pieces[0][PAWN] = 1u128 << 49;   // white pawn J5
        b.pieces[1][PAWN] = 1u128 << 48;   // black pawn I5 (the double-stepped pawn)
        b.pieces[0][KING] = 1u128 << 0;
        b.pieces[1][KING] = 1u128 << 79;
        let ml = b.gen_pseudo_legal();
        assert!(ml.iter().any(|&(fr, to, _)| fr == 49 && to == 58),
            "white J5 pawn must be able to capture e.p. to I6 (no wrap to A-file)");
        // It must NOT produce any move landing off the geometric diagonal (e.g. file 0).
        assert!(!ml.iter().any(|&(fr, to, _)| fr == 49 && (to % 10) == 0),
            "white edge e.p. must not wrap to the A file");

        // Black pawn on A4 (file 0, rank 3 = sq 30) captures e.p. to B3 (sq 21)
        // when white pawn double-stepped B2->B4, ep square = B3 (21).
        let mut b2 = Board { pieces: [[0; 8]; 2], side: 1, castling: 0,
            ep_square: Some(21), halfmove_clock: 0, fullmove: 1 };
        b2.pieces[1][PAWN] = 1u128 << 30;  // black pawn A4
        b2.pieces[0][PAWN] = 1u128 << 31;  // white pawn B4
        b2.pieces[0][KING] = 1u128 << 5;
        b2.pieces[1][KING] = 1u128 << 75;
        let ml2 = b2.gen_pseudo_legal();
        assert!(ml2.iter().any(|&(fr, to, _)| fr == 30 && to == 21),
            "black A4 pawn must be able to capture e.p. to B3");
        assert!(!ml2.iter().any(|&(fr, to, _)| fr == 30 && (to % 10) == 9),
            "black edge e.p. must not wrap to the J file");
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// RUST MCTS — tree lives in Rust, Python only feeds the neural network
// ═══════════════════════════════════════════════════════════════════════════════

const POLICY_SIZE_MCTS: usize = 7000;
const VIRTUAL_LOSS_V: i32 = 3;
// MCTS parameters from lc0 params.cc — tuned over millions of games.
const C_PUCT_V: f32 = 1.745;
const FPU_REDUCTION_V: f32 = 0.330;        // насколько пессимистичен непосещённый ход (lc0)
const C_PUCT_FACTOR: f32 = 3.894;   // CPuctFactor — multiplier for logarithmic growth
const C_PUCT_BASE: f32 = 38739.0;   // CPuctBase — inflection point
// Dirichlet alpha computed dynamically: max(10/n_children, 0.1). See expand().
const DIRICHLET_EPS_V: f64 = 0.35; // raised from 0.25 — more exploration at start

// MLH normalization (must match CapablancaNet.MLH_PLY_NORM in Python).
// NN outputs [0,1] = "fraction of MLH_PLY_NORM half-moves". Multiplied in backup.
const MLH_PLY_NORM: f32 = 200.0;
// LC0 MEvaluator constants (params.cc:597-600). Effect activates only when |q| > THRESHOLD.
const M_SLOPE: f32 = 0.0027;
const M_CAP: f32 = 0.0345;
const M_THRESHOLD: f32 = 0.8;

// MctsNode without Board — like lc0.
// Board is stored only in SingleMcts.root_board.
// Position is reconstructed in expand/collect_leaves by traversing from root.
// Size: ~62 bytes instead of ~300 bytes → 8192 nodes = 500KB (fits in L2).
//
// Bounds (lower, upper): proven value range of a node from its POV.
//   -1 = LOSS, 0 = DRAW, +1 = WIN. Default (-1, +1) = nothing proven.
//   Terminals: lower == upper == game result.
//   Bounds prop. (LC0 StickyEndgames, search.cc:2302) — when all children lose →
//   parent is proven as win. Used in select() to redirect simulations from solved branches.
// Terminal kinds — for correct tree reuse.
// Natural terminals (checkmate/stalemate/50-move/insufficient) — PERMANENT (position-derived).
// TwoFold — path-dependent: may become invalid after root shift.
// Default (0) = either non-terminal, or bounds-proven (also path-dependent via children).
const TERMINAL_KIND_NONE: u8 = 0;     // not a terminal OR bounds-proven
const TERMINAL_KIND_NATURAL: u8 = 1;  // checkmate/stalemate/50-move/insufficient — permanent
const TERMINAL_KIND_TWOFOLD: u8 = 2;  // 2-fold inside tree — path-dependent

struct MctsNode {
    move_from_parent: u32,  // move used to reach this node
    prior: f32,
    visits: i32,
    wl: f32,               // running average Q (lc0: FinalizeScoreUpdate)
    d: f32,                // running average Draw probability (for contempt: Q = WL + draw_score*D)
    m: f32,                // running average remaining plies (LC0 MLH). In PLY units (not normalized).
    virtual_loss: i32,
    children: Vec<usize>,
    is_expanded: bool,
    is_terminal: bool,
    terminal_kind: u8,     // see TERMINAL_KIND_*
    lower: i8,             // lower bound (proven worst-case) from POV of this node
    upper: i8,             // upper bound (proven best-case)
    side: u8,              // whose turn to move in this node (0=white, 1=black)
    parent: Option<usize>,
    // Position hash for O(1) repetition lookup. Set in expand().
    // 0 for unexpanded nodes — invalid for comparison.
    position_hash: u64,
}

impl MctsNode {
    fn new(move_from_parent: u32, prior: f32, side: u8, parent: Option<usize>) -> Self {
        MctsNode {
            move_from_parent, prior, side,
            visits: 0, wl: 0.0, d: 0.0, m: 0.0, virtual_loss: 0,
            children: Vec::new(),
            is_expanded: false, is_terminal: false,
            terminal_kind: TERMINAL_KIND_NONE,
            lower: -1, upper: 1,  // nothing proven
            parent,
            position_hash: 0,
        }
    }
    // wl is stored in this node's OWN side-to-move POV, and select() scores a
    // child as `-child.q()` (negamax). A virtual loss must make the in-flight
    // node LESS attractive to the parent — i.e. push `-q` DOWN, i.e. push q UP.
    // So each virtual visit counts as a WIN (+1) in the node's own POV: a win
    // for this side is a loss for the parent doing the selecting. Subtracting
    // here (the old code) did the opposite and made parallel selects collapse
    // onto the same in-flight leaf, under-filling the GPU batch.
    fn q(&self) -> f32 {
        if self.virtual_loss > 0 {
            let total = self.visits + self.virtual_loss;
            if total > 0 { (self.wl * self.visits as f32 + self.virtual_loss as f32) / total as f32 }
            else { 0.0 }
        } else {
            self.wl
        }
    }

    // Q biased by a contempt factor on the running draw probability.
    // Q_eff = wl + c * d (per-visit averages). vloss correction matches q():
    // visits scale up the biased Q, then we add vloss (virtual win in own POV)
    // and divide by (visits + vloss).
    fn q_with_contempt(&self, contempt: f32) -> f32 {
        if contempt == 0.0 { return self.q(); }
        let biased = self.wl + contempt * self.d;
        if self.virtual_loss > 0 {
            let total = self.visits + self.virtual_loss;
            if total > 0 { (biased * self.visits as f32 + self.virtual_loss as f32) / total as f32 }
            else { 0.0 }
        } else {
            biased
        }
    }
}

struct Arena { nodes: Vec<MctsNode> }
impl Arena {
    fn new(cap: usize) -> Self { Arena { nodes: Vec::with_capacity(cap) } }
    fn add(&mut self, n: MctsNode) -> usize { let i = self.nodes.len(); self.nodes.push(n); i }
    fn get(&self, i: usize) -> &MctsNode { &self.nodes[i] }
    fn get_mut(&mut self, i: usize) -> &mut MctsNode { &mut self.nodes[i] }
}

fn xorshift64(s: &mut u64) -> f64 {
    *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17;
    (*s as f64) / (u64::MAX as f64)
}

// FIX: original Marsaglia-Tsang only works for alpha >= 1/3.
// For alpha=0.3: d = 0.3 - 1/3 = -0.033 → sqrt(9*d) = sqrt(-0.3) = NaN.
// NaN priors → select() always chose children[0] → entropy=0, top1=1.
// Fix: sample_gamma with reduction Gamma(a) = Gamma(a+1) * U^(1/a) for a < 1.
fn sample_gamma(alpha: f64, rng: &mut u64) -> f64 {
    if alpha >= 1.0 {
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let u1 = xorshift64(rng).max(1e-15);
            let u2 = xorshift64(rng);
            let x = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 { continue; }
            let u = xorshift64(rng);
            if u < 1.0 - 0.0331 * x.powi(4) { return d * v; }
            if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) { return d * v; }
        }
    } else {
        // Gamma(alpha) = Gamma(alpha+1) * U^(1/alpha), correct for any alpha > 0
        let g = sample_gamma(alpha + 1.0, rng);
        let u = xorshift64(rng).max(1e-15);
        g * u.powf(1.0 / alpha)
    }
}

fn dirichlet_noise(alpha: f64, n: usize, rng: &mut u64) -> Vec<f64> {
    let mut out: Vec<f64> = (0..n).map(|_| sample_gamma(alpha, rng)).collect();
    let sum: f64 = out.iter().sum();
    if sum > 0.0 { out.iter_mut().for_each(|x| *x /= sum); }
    out
}

struct SingleMcts {
    // Диагностика веток выхода select(): [терминал, нераскрытый, БЕЗ ДЕТЕЙ].
    // Третья ветка возвращает None не откатывая ничего — если поиск встал,
    // виновата она.
    dbg: [u64; 3],
    arena: Arena,
    root: usize,
    root_board: Board,
    pending: Vec<usize>,
    pending_boards: Vec<Board>,
    position_history: Vec<u64>,
    // root_history[0] = root_board, [1..] = moves BACKWARD from root (up to HISTORY_LEN-1 entries).
    // During leaf-walk we collect history by prepending new positions.
    root_history: Vec<Board>,
    // KLD-early-exit: snapshot of previous root visits distribution.
    // Vec<(move_int, visits)>. None if no snapshot yet (or after root reset).
    // Computed in Rust to avoid marshalling 7000-vector to Python every 2 MCTS steps.
    kld_prev_snapshot: Option<Vec<(u32, i32)>>,
    // Accumulating tree reuse: root visits AT THE START of the current move
    // (i.e. visits inherited via tree reuse from the previous move).
    // sims_done_this_move = root.visits - move_start_visits → honest remaining
    // new budget for best_move_is_decided, without "choking" due to reused visits.
    move_start_visits: i32,
    // Contempt: PUCT selection uses Q_eff = wl + contempt * d (per node, child POV).
    // 0.0 = standard MCTS, > 0 = avoid draws (aggressive play vs weaker opponents),
    // < 0 = accept draws. Applied only inside `select`, never to backup/bounds —
    // statistics remain valid if contempt changes between moves.
    contempt: f32,
    // Base CPuct for the lc0 selection formula. Its tuned default (1.745) was
    // fitted on 8x8 chess with ~35 legal moves; this board has ~45, so the
    // right amount of exploration is an open question — hence a setter.
    c_puct: f32,
    fpu_reduction: f32,
    // Dirichlet noise on root priors (Lc0 self-play exploration). True for
    // training; flipped off for eval / FSF / lagged play where we want a
    // deterministic measurement of the network's actual choice.
    add_dirichlet: bool,
    // Per-slot repetition planes during search (match training's get_board_tensor).
    // Default false = legacy slot-0-only encoding. See ROADMAP / KNOWN_QUIRKS.
    rep_search_perslot: bool,
    // Python-side "this game is done" (resigned / adjudicated / dropped). The
    // Rust tree cannot see those verdicts — `is_over()` only knows the board
    // rules — so without this flag collect_leaves kept walking resigned games
    // and spending GPU batch slots on them. With a 60%+ resign rate that is a
    // large share of every batch.
    finished: bool,
    // is_over() зовётся на каждом шаге и гоняет gen_legal корня; корень и
    // position_history меняет только make_move, он кэш и сбрасывает.
    over_cache: Option<bool>,
}

/// Выбранный лист до кодирования: history[0] — сам лист.
struct LeafEnc { history: Vec<Board>, rep: Vec<bool> }

// Партии пула независимы, поэтому выбор листьев и применение выводов сети идут
// по партиям параллельно. Свой пул, а не глобальный rayon: число потоков не
// должно зависеть от того, кто ещё в процессе пользуется rayon.
// Потоки пула не переживают fork: дочерний процесс, получивший пул родителя,
// повис бы навсегда. Поэтому пул привязан к pid и в потомке строится заново.
static POOL: std::sync::Mutex<Option<(u32, &'static rayon::ThreadPool)>> = std::sync::Mutex::new(None);
fn pool() -> &'static rayon::ThreadPool {
    let mut g = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let pid = std::process::id();
    if let Some((p, pool)) = *g { if p == pid { return pool; } }
    let n = std::env::var("CAPA_MCTS_THREADS").ok().and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8));
    let pool: &'static rayon::ThreadPool = Box::leak(Box::new(
        rayon::ThreadPoolBuilder::new().num_threads(n.max(1))
            .thread_name(|i| format!("mcts-{i}")).build().expect("rayon pool")));
    *g = Some((pid, pool));
    pool
}

fn compute_board_hash(b: &Board) -> u64 {
    let mut h: u64 = b.side as u64 * 0x9e3779b97f4a7c15;
    for c in 0..2usize {
        for p in 0..8usize {
            let lo = b.pieces[c][p] as u64;
            let hi = (b.pieces[c][p] >> 64) as u64;
            h ^= lo.wrapping_mul(0x517cc1b727220a95u64.wrapping_add((c * 8 + p) as u64));
            h ^= hi.wrapping_mul(0xbf58476d1ce4e5b9u64.wrapping_add((c * 8 + p) as u64));
            h = h.rotate_left(17);
        }
    }
    h ^= (b.castling as u64).wrapping_mul(0x6c62272e07bb0142);
    h ^= b.ep_square.map(|s| s as u64 + 1).unwrap_or(0).wrapping_mul(0x94d049bb133111eb);
    h
}

impl SingleMcts {
    fn board_hash(b: &Board) -> u64 { compute_board_hash(b) }

    #[cfg(test)]
    fn new(board: Board) -> Self {
        let h = Self::board_hash(&board);
        Self::new_with_history(board.clone(), vec![board], vec![h])
    }

    /// `position_history` carries the REAL game history since the last
    /// irreversible move (same invariant as `CapablancaEngine::position_history`,
    /// root included). Without it a tree built mid-game could not see that a
    /// line repeats a position already played, so eval / FSF / lagged play
    /// walked into (or missed) repetition draws. Self-play was unaffected only
    /// because it builds the tree from the start position and mirrors every
    /// move through `make_move`.
    fn new_with_history(board: Board, root_history: Vec<Board>,
                        position_history: Vec<u64>) -> Self {
        let side = board.side as u8;
        let initial_hash = Self::board_hash(&board);
        let mut arena = Arena::new(8192);
        let root = arena.add(MctsNode::new(0, 1.0, side, None));
        arena.get_mut(root).position_hash = initial_hash;  // root always has valid hash
        let position_history = if position_history.is_empty() {
            vec![initial_hash]
        } else {
            position_history
        };
        SingleMcts {
            arena, root, root_board: board,
            pending: Vec::new(), pending_boards: Vec::new(),
            position_history,
            root_history,
            kld_prev_snapshot: None,
            dbg: [0; 3],
            move_start_visits: 0,
            contempt: 0.0,
            c_puct: C_PUCT_V,
            fpu_reduction: FPU_REDUCTION_V,
            add_dirichlet: true,
            rep_search_perslot: false,
            finished: false,
            over_cache: None,
        }
    }

    /// Per-slot repetition flags for a leaf's history, matching the training-side
    /// `rep_flags()` semantics: each history board is flagged if its position has
    /// occurred ≥2 times in the full context (game position_history + the
    /// reconstructed hypothetical path root→leaf). Used only when
    /// rep_search_perslot is on. O(HISTORY_LEN × context) — cheap.
    fn history_reps_at(&self, idx: usize, history: &[Board]) -> Vec<bool> {
        let mut context: Vec<u64> = self.position_history.clone();
        // Replay root→leaf, pushing each non-root position hash (root is already
        // in position_history → not double-counted).
        let mut path = Vec::new();
        let mut cur = idx;
        while cur != self.root {
            let node = self.arena.get(cur);
            path.push(node.move_from_parent);
            match node.parent { Some(p) => cur = p, None => break }
        }
        let mut board = self.root_board.clone();
        for &m in path.iter().rev() {
            if m != 0 {
                let pv = m & 0b111;
                let t  = (m >> 3) & 0x7F;
                let f  = (m >> 10) & 0x7F;
                let p  = if pv == 0 { None } else { Some((pv - 1) as usize) };
                board.apply_move(f, t, p);
            }
            context.push(compute_board_hash(&board));
        }
        history.iter().map(|b| {
            let h = compute_board_hash(b);
            context.iter().filter(|&&x| x == h).count() >= 2
        }).collect()
    }

    /// Snapshot of current root visits distribution for KLD-early-exit.
    /// Stores (move_int, visits) for each root child.
    fn kld_take_snapshot(&mut self) {
        let root_children = self.arena.get(self.root).children.clone();
        let mut snap: Vec<(u32, i32)> = Vec::with_capacity(root_children.len());
        for ci in root_children {
            let c = self.arena.get(ci);
            snap.push((c.move_from_parent, c.visits));
        }
        self.kld_prev_snapshot = Some(snap);
    }

    /// KL(prev || curr) over root visits. Returns +inf if no snapshot
    /// or if either side has 0 visits (KL undefined).
    /// O(N_children^2) due to linear search, but N is usually < 60.
    fn kld_compute_gain(&self) -> f32 {
        let prev = match &self.kld_prev_snapshot {
            Some(s) if !s.is_empty() => s,
            _ => return f32::INFINITY,
        };
        let root = self.arena.get(self.root);
        let curr_total: i32 = root.children.iter().map(|&ci| self.arena.get(ci).visits).sum();
        let prev_total: i32 = prev.iter().map(|(_, v)| *v).sum();
        if curr_total <= 0 || prev_total <= 0 { return f32::INFINITY; }
        let pt = prev_total as f32;
        let ct = curr_total as f32;
        let eps = 1e-8_f32;
        let mut kl = 0.0_f32;
        for &(m, pv) in prev {
            if pv == 0 { continue; }
            let p = pv as f32 / pt;
            // Find curr visits for move m (linear search; N_children usually < 60)
            let mut cv: i32 = 0;
            for &ci in &root.children {
                if self.arena.get(ci).move_from_parent == m {
                    cv = self.arena.get(ci).visits;
                    break;
                }
            }
            let q = cv as f32 / ct;
            kl += p * ((p + eps).ln() - (q + eps).ln());
        }
        kl
    }

    /// Resets the KLD snapshot. Called on make_move (root shift),
    /// renoise_root, or any change to root structure.
    fn kld_reset(&mut self) {
        self.kld_prev_snapshot = None;
    }

    // Reconstructs Board for node idx by traversing from root.
    // O(depth) — usually 10-30 moves, fast.
    fn board_at(&self, idx: usize) -> Board {
        // Collect path from node up to root
        let mut path = Vec::new();
        let mut cur = idx;
        while cur != self.root {
            let node = self.arena.get(cur);
            path.push(node.move_from_parent);
            match node.parent {
                Some(p) => cur = p,
                None => break,
            }
        }
        // Apply moves from root downward
        let mut board = self.root_board.clone();
        for &m in path.iter().rev() {
            if m != 0 {
                let pv = m & 0b111;
                let t  = (m >> 3) & 0x7F;
                let f  = (m >> 10) & 0x7F;
                let p  = if pv == 0 { None } else { Some((pv - 1) as usize) };
                board.apply_move(f, t, p);
            }
        }
        board
    }

    /// Reconstructs Board AND history (HISTORY_LEN last positions) for node idx.
    /// history[0] = leaf, history[1] = 1 move back, ..., history[k] = root_history[k - path_len].
    /// Used for history-planes encoding of a leaf.
    fn board_with_history_at(&self, idx: usize) -> (Board, Vec<Board>) {
        let mut path = Vec::new();
        let mut cur = idx;
        while cur != self.root {
            let node = self.arena.get(cur);
            path.push(node.move_from_parent);
            match node.parent {
                Some(p) => cur = p,
                None => break,
            }
        }
        // Replay forward, recording intermediate positions
        let mut board = self.root_board.clone();
        let mut forward_boards: Vec<Board> = Vec::with_capacity(path.len() + 1);
        forward_boards.push(board.clone());  // root
        for &m in path.iter().rev() {
            if m != 0 {
                let pv = m & 0b111;
                let t  = (m >> 3) & 0x7F;
                let f  = (m >> 10) & 0x7F;
                let p  = if pv == 0 { None } else { Some((pv - 1) as usize) };
                board.apply_move(f, t, p);
            }
            forward_boards.push(board.clone());
        }
        let leaf = forward_boards.last().unwrap().clone();

        // Collect history newest→oldest:
        //   first the tree path (from leaf toward root, excluding duplicate root_board)
        //   then root_history[1..] (root_board already taken as last path element)
        let mut history: Vec<Board> = Vec::with_capacity(HISTORY_LEN);
        for b in forward_boards.iter().rev() {
            history.push(b.clone());
            if history.len() >= HISTORY_LEN { break; }
        }
        if history.len() < HISTORY_LEN {
            // root_history[0] == self.root_board → skip, start from [1]
            for b in self.root_history.iter().skip(1) {
                history.push(b.clone());
                if history.len() >= HISTORY_LEN { break; }
            }
        }
        (leaf, history)
    }

    fn select(&mut self) -> Option<usize> {
        let mut idx = self.root;
        loop {
            // Terminals: back up known value upward (LC0-style).
            // Without this the simulation is lost → parent Q doesn't converge to terminal,
            // PUCT keeps experimenting instead of using the known outcome.
            let (is_terminal, terminal_v, terminal_d, terminal_m) = {
                let n = self.arena.get(idx);
                (n.is_terminal, n.wl, n.d, n.m)
            };
            if is_terminal {
                // Terminal: m = 0 (game over), plies_from_leaf incremented in backup
                self.dbg[0] += 1;
                self.backup(idx, terminal_v, terminal_d, terminal_m);
                return None;
            }
            let is_exp = self.arena.get(idx).is_expanded;
            let no_kids = self.arena.get(idx).children.is_empty();
            if !is_exp { self.dbg[1] += 1; return Some(idx); }
            if no_kids { self.dbg[2] += 1; return None; }
            let node = self.arena.get(idx);

            let parent_visits = (self.arena.get(idx).visits + self.arena.get(idx).virtual_loss).max(1);
            let sqrt_n = (parent_visits as f32).sqrt();

            // Dynamic CPUCT using lc0 formula (params.cc):
            //   cpuct = CPuct + CPuctFactor * ln((N + CPuctBase) / CPuctBase)
            // Tuned values: CPuct=1.745, CPuctFactor=3.894, CPuctBase=38739
            // At N=0: cpuct ≈ 1.745, at N=10K: ≈ 2.7, at N=100K: ≈ 4.0
            let cpuct = self.c_puct
                + C_PUCT_FACTOR * ((parent_visits as f32 + C_PUCT_BASE) / C_PUCT_BASE).ln();

            // FPU ("first play urgency") — the value an UNVISITED child is scored
            // with. LC0 params.cc:568-572 and its resolution at params.cc:661-667:
            //
            //   FpuStrategy       = "reduction"
            //   FpuStrategyAtRoot = "same"   → root inherits "reduction"
            //   FpuValueAtRoot    = 1.0      → DEAD unless the strategy is switched
            //                                  to "absolute" by hand
            //
            //   kFpuAbsoluteAtRoot = ("same" && kFpuAbsolute) || ("same"=="absolute")
            //                      = false
            //   kFpuValueAtRoot    = ("same") ? kFpuValue : 1.0  = 0.330
            //
            // So in LC0 the root uses reduction 0.330, exactly like every other node.
            //
            // This port used to hardcode `fpu = 1.0` at the root, reading the dead
            // FpuValueAtRoot default as if it were in force. +1.0 is the top of the
            // value scale ("certain win"), so every unvisited root child outscored
            // every visited one until it had been visited once: the search was
            // FORCED to sweep all ~42 root moves before deepening into any.
            // At `--simulations 100` that is 2.4 visits per move — measured 2.3 —
            // and the stored policy target came out uniform. Fixed 2026-09-08,
            // see docs/experiments/policy_target_collapse.md.
            let parent_q = self.arena.get(idx).q();
            let n_ch = self.arena.get(idx).children.len();
            let fpu = {
                let fpu_reduction = self.fpu_reduction;
                let mut visited_pol = 0.0f32;
                for ci_pos in 0..n_ch {
                    let ci = self.arena.get(idx).children[ci_pos];
                    let c = self.arena.get(ci);
                    if c.visits > 0 || c.virtual_loss > 0 { visited_pol += c.prior; }
                }
                (parent_q - fpu_reduction * visited_pol.sqrt()).max(-1.0)
            };

            let mut best = f32::NEG_INFINITY;
            let mut best_ci = self.arena.get(idx).children[0];
            // Pre-compute data for M-utility (LC0 MEvaluator, search.cc:111).
            // Effect activates only if parent_q is "strongly decided" (|q| > THRESHOLD).
            // This makes M-bias cheap in normal positions and strong in endgames.
            let parent_m = self.arena.get(idx).m;
            let m_active = parent_q.abs() > M_THRESHOLD;

            // Children are sorted by prior descending (SortEdges in expand). Among
            // UNVISITED children fpu is constant, so score = fpu + cpuct*prior*sqrt_n
            // is monotone in prior → the first unvisited we meet already dominates all
            // later unvisited ones, and we can skip the unvisited tail. But VISITED
            // children can sit anywhere in the sorted order (visits accrue over time,
            // tree reuse, etc.) and may carry a decisive bounds bias (±100) or M-utility
            // despite a low prior — so they must ALL be scored. The old code broke after
            // the first unvisited child and could miss a proven-winning low-prior child
            // (c.upper==-1, +100), defeating the StickyEndgames redirect.
            let mut seen_unvisited = false;
            for ci_pos in 0..n_ch {
                let ci = self.arena.get(idx).children[ci_pos];
                let c = self.arena.get(ci);
                let started = c.visits + c.virtual_loss;
                if started == 0 {
                    // later unvisited children have ≤ prior → can't beat this one
                    if seen_unvisited { continue; }
                    seen_unvisited = true;
                }
                // Negamax: child.q() in child's POV. Negate to get parent's POV.
                // Contempt biases Q toward/away from draws — 0.0 means standard MCTS.
                let q_val = if started > 0 { -c.q_with_contempt(self.contempt) } else { fpu };
                let mut score = q_val + cpuct * c.prior * sqrt_n / (1 + started) as f32;
                // Bounds-aware bias (LC0 StickyEndgames):
                //   c.upper == -1 → child guaranteed losing → parent wins: boost.
                //   c.lower == +1 → child guaranteed winning → parent loses: suppress.
                if c.upper == -1 { score += 100.0; }
                else if c.lower == 1 { score -= 100.0; }
                // M-utility: prefer short wins / long losses.
                // Applied only for visited children (for unvisited m=0, no data).
                if m_active && started > 0 {
                    let dm = (M_SLOPE * (c.m - parent_m)).clamp(-M_CAP, M_CAP);
                    // q_val = -c.q() — move evaluation from parent's perspective.
                    //   q_val > 0 (winning move for parent) → sign(-q_val) = -1 → penalize dm>0 (long win)
                    //   q_val < 0 (losing move) → sign(-q_val) = +1 → bonus dm>0 (delay the loss)
                    let m_util = dm * (-q_val).signum() * q_val.abs();
                    score += m_util;
                }
                if !score.is_nan() && score > best { best = score; best_ci = ci; }
            }
            idx = best_ci;
        }
    }

    fn apply_vloss(&mut self, mut idx: usize, delta: i32) {
        loop {
            let n = self.arena.get_mut(idx);
            n.virtual_loss = if delta < 0 { (n.virtual_loss + delta).max(0) } else { n.virtual_loss + delta };
            match n.parent { Some(p) => idx = p, None => break }
        }
    }

    /// Returns total_count = how many times the leaf position has occurred in total:
    ///   - in the actual game history (position_history includes root)
    ///   - in the path from ROOT (excl.) to leaf (incl., if leaf != root)
    ///
    /// Optimization: uses position_hash stored in nodes during expand.
    /// Old version replayed moves forward from root = O(P²) with board.apply_move.
    /// New version = O(P) reads from arena.
    fn rep_count_at_leaf(&self, leaf_idx: usize, leaf_board: &Board) -> u32 {
        let leaf_hash = compute_board_hash(leaf_board);
        let history_count = self.position_history.iter()
            .filter(|&&h| h == leaf_hash).count() as u32;

        // Path count: count leaf only if it is NOT root (root already in position_history,
        // don't double-count). Then walk UP: count intermediate nodes (not root).
        //
        // Without the `leaf_idx == self.root` check, start=1 on first root expand gave
        // total = history(1) + path(1) = 2 → root marked as 2-fold terminal
        // → MCTS never expanded children → entire search broke.
        let mut path_count = if leaf_idx == self.root { 0u32 } else { 1u32 };
        let mut cur = leaf_idx;
        while let Some(parent) = self.arena.get(cur).parent {
            if parent == self.root { break; }
            let pn = self.arena.get(parent);
            // position_hash is set on expand. If 0 → unexpanded, skip comparison.
            if pn.position_hash != 0 && pn.position_hash == leaf_hash {
                path_count += 1;
            }
            cur = parent;
        }
        history_count + path_count
    }

    /// 2-fold repetition inside the tree = draw (LC0 search heuristic).
    ///
    /// The ROOT is exempt: two-fold is not a draw by the rules, it only tells
    /// the search that a *line* returns to a known position. Once the real game
    /// `position_history` is carried into the tree, a root that already repeated
    /// once would otherwise expand as a terminal draw — no children, empty
    /// policy, no move to play. A genuine 3-fold root is handled by `is_over()`.
    ///
    /// Двукратный повтор — ничья, только если прошлое вхождение в самом дереве
    /// (корень или ниже), как у lc0 (depth >= PliesSincePrevRepetition). Повтор
    /// позиции из партии до корня требует настоящего третьего раза: иначе поиск
    /// видел ничью в любом возврате к старой позиции.
    fn is_repetition_at_leaf(&self, leaf_idx: usize, leaf_board: &Board) -> bool {
        if leaf_idx == self.root { return false; }
        let h = compute_board_hash(leaf_board);
        let mut cur = leaf_idx;
        while let Some(p) = self.arena.get(cur).parent {
            if self.arena.get(p).position_hash == h { return true; }
            if p == self.root { break; }
            cur = p;
        }
        self.rep_count_at_leaf(leaf_idx, leaf_board) >= 3
    }

    // board is passed externally (already reconstructed via board_at or stored in pending_boards)
    fn expand(&mut self, idx: usize, board: &Board, policy: &[f32], add_noise: bool, rng: &mut u64) {
        // First record position_hash — needed for O(1) repetition check in descendants.
        let board_hash = compute_board_hash(board);
        self.arena.get_mut(idx).position_hash = board_hash;

        let legal = board.gen_legal();
        // Terminals: natural (checkmate/stalemate/50-move/insufficient) — permanent,
        // 2-fold — path-dependent (LC0-style), requires revalidation after tree reuse.
        let natural_terminal = legal.is_empty()
            || board.halfmove_clock >= 100
            || board.is_insufficient_material();
        let twofold_terminal = !natural_terminal && self.is_repetition_at_leaf(idx, board);

        if natural_terminal || twofold_terminal {
            // Determine result from POV of the side at this node
            let side = board.side;
            let v: i8 = if legal.is_empty() {
                if board.in_check(side) { -1 } else { 0 }  // mate vs stalemate
            } else { 0 };  // draw rule
            let n = self.arena.get_mut(idx);
            n.is_terminal = true;
            n.is_expanded = true;
            n.terminal_kind = if natural_terminal { TERMINAL_KIND_NATURAL } else { TERMINAL_KIND_TWOFOLD };
            n.lower = v;
            n.upper = v;
            n.wl = v as f32;
            n.d = if v == 0 { 1.0 } else { 0.0 };
            return;
        }
        let n = legal.len();
        let side = board.side;
        let mut priors: Vec<f32> = legal.iter().map(|&(f, t, p)| {
            let pi = Board::move_to_idx(f, t, p, side);
            if pi < policy.len() { policy[pi] } else { 1e-8 }
        }).collect();
        let sum: f32 = priors.iter().sum();
        if sum <= 1e-12 { priors.iter_mut().for_each(|x| *x = 1.0/n as f32); }
        else { priors.iter_mut().for_each(|x| *x /= sum); }
        if add_noise {
            let dynamic_alpha = (10.0_f64 / n as f64).max(0.1);
            let noise = dirichlet_noise(dynamic_alpha, n, rng);
            for (p, &nd) in priors.iter_mut().zip(noise.iter()) {
                *p = (1.0 - DIRICHLET_EPS_V as f32) * *p + DIRICHLET_EPS_V as f32 * nd as f32;
            }
        }
        // Child nodes: store only the move and prior — Board not needed
        let parent_side = board.side;
        let child_side = (1 - parent_side) as u8;
        let mut child_ids = Vec::with_capacity(n);
        for (i, &(f, t, p)) in legal.iter().enumerate() {
            let m = (f << 10) | (t << 3) | p.map(|pr| pr as u32 + 1).unwrap_or(0);
            let ci = self.arena.add(MctsNode::new(m, priors[i], child_side, Some(idx)));
            child_ids.push(ci);
        }
        // Sort children by prior descending (LC0 SortEdges).
        // Enables early-exit in select(): first unvisited child is always best
        // among all unvisited (highest P), so we can stop after seeing 2 unvisited.
        let mut pairs: Vec<(usize, f32)> = child_ids.iter()
            .map(|&ci| (ci, self.arena.get(ci).prior))
            .collect();
        pairs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        self.arena.get_mut(idx).children = pairs.into_iter().map(|(ci, _)| ci).collect();
        self.arena.get_mut(idx).is_expanded = true;
    }

    fn backup(&mut self, mut idx: usize, value: f32, draw_prob: f32, mlh_ply: f32) {
        // Running averages (LC0 FinalizeScoreUpdate):
        //   wl += (v*sign - wl) / (n + 1)            — sign alternates (negamax)
        //   d  += (d_leaf - d) / (n + 1)             — D doesn't flip (draw is symmetric)
        //   m  += (mlh_leaf + plies_from_leaf - m) / (n + 1)
        //     ↑ CRITICAL FIX (Gemini): add 1 at EVERY level going up from leaf.
        //     Leaf — m_ply from leaf. Parent — m_ply+1 (one move earlier = one more move left).
        //     Grandparent — m_ply+2. And so on.
        // virtual_loss is NOT touched here — it is owned by the caller, which
        // pairs every collect-time `apply_vloss(+V)` with an explicit
        // `apply_vloss(-V)` in apply_inference. Decrementing here too caused
        // a double-removal: each finished leaf zeroed vloss along its path
        // including the contributions of *other* in-flight leaves through
        // shared ancestors. That broke virtual-loss-as-divergence: parallel
        // selects collapsed back onto the same line. Same issue for the
        // terminal case in `select`, which calls backup directly without a
        // prior apply_vloss(+V) — now it cannot steal anyone's vloss.
        let mut sign = 1.0f32;
        let mut plies_from_leaf = 0.0f32;
        loop {
            let n = self.arena.get_mut(idx);
            n.visits += 1;
            n.wl += (value * sign - n.wl) / n.visits as f32;
            n.d  += (draw_prob - n.d) / n.visits as f32;
            n.m  += (mlh_ply + plies_from_leaf - n.m) / n.visits as f32;
            sign *= -1.0;
            plies_from_leaf += 1.0;
            match n.parent { Some(p) => idx = p, None => break }
        }
    }

    /// Bounds propagation from a newly proven terminal upward (LC0 StickyEndgames).
    /// When a node becomes terminal or gets tighter bounds — parent may also be proven.
    /// new_lower_parent = max over children of -child.upper  (best guaranteed result)
    /// new_upper_parent = max over children of -child.lower  (best possible result)
    /// If new_lower == new_upper → parent proven → mark as terminal and continue upward.
    fn propagate_bounds_from(&mut self, from_idx: usize) {
        let mut cur = from_idx;
        while let Some(parent) = self.arena.get(cur).parent {
            if !self.maybe_set_bounds(parent) { break; }
            cur = parent;
        }
    }

    fn maybe_set_bounds(&mut self, parent: usize) -> bool {
        if self.arena.get(parent).is_terminal { return false; }
        let n_ch = self.arena.get(parent).children.len();
        if n_ch == 0 { return false; }

        let mut new_lower: i8 = -1;
        let mut new_upper: i8 = -1;
        for ci_pos in 0..n_ch {
            let ci = self.arena.get(parent).children[ci_pos];
            let c = self.arena.get(ci);
            let pl = -c.upper;  // worst-case parent value via this child
            let pu = -c.lower;  // best-case parent value via this child
            if pl > new_lower { new_lower = pl; }
            if pu > new_upper { new_upper = pu; }
        }

        let (old_wl, old_d, old_lower, old_upper, p_visits) = {
            let p = self.arena.get(parent);
            (p.wl, p.d, p.lower, p.upper, p.visits)
        };
        if new_lower == old_lower && new_upper == old_upper { return false; }

        let became_terminal = new_lower == new_upper;
        let new_wl = new_lower as f32;
        let new_d = if new_lower == 0 { 1.0 } else { 0.0 };

        let p_mut = self.arena.get_mut(parent);
        p_mut.lower = new_lower;
        p_mut.upper = new_upper;
        if became_terminal {
            p_mut.is_terminal = true;
            p_mut.wl = new_wl;
            p_mut.d  = new_d;

            // LC0 AdjustForTerminal (node.cc:368):
            // Previous p.wl was a running-average from NN evaluations. Now this value
            // is proven exactly as `new_wl`. All ancestors averaged this node over
            // p_visits visits with stale old_wl. Apply correction upward.
            // Formula: ancestor.wl += sign * p_visits * (new_wl - old_wl) / ancestor.visits
            // Sign alternates (negamax). D does not flip sign.
            if p_visits > 0 {
                let v_delta = (new_wl - old_wl) * p_visits as f32;
                let d_delta = (new_d  - old_d ) * p_visits as f32;
                let mut sign = -1.0f32;  // first ancestor in flipped POV
                let mut cur = parent;
                while let Some(gp) = self.arena.get(cur).parent {
                    let stop = self.arena.get(gp).is_terminal;
                    let gn = self.arena.get_mut(gp);
                    if gn.visits > 0 && !stop {
                        let n_inv = 1.0 / gn.visits as f32;
                        gn.wl = (gn.wl + sign * v_delta * n_inv).clamp(-1.0, 1.0);
                        gn.d  = (gn.d  + d_delta * n_inv).clamp(0.0, 1.0);
                    }
                    if stop { break; }
                    cur = gp;
                    sign *= -1.0;
                }
            }
        }
        true  // bounds shifted — continue propagation upward
    }

    // Early stopping — if the best move mathematically cannot be caught by
    // the second-best within remaining simulations, skip this game.
    // IMPORTANT: only triggers if root is already expanded AND has enough visits.
    // Without the root.visits check, tree was skipped BEFORE first simulation → zero policy.
    fn best_move_is_decided(&self, sims_remaining: i32) -> bool {
        let root = self.arena.get(self.root);
        // Don't touch unexpanded trees or trees with fewer than 2 children
        if !root.is_expanded || root.children.len() < 2 { return false; }
        // Need a minimum visit threshold for statistics to be meaningful
        if root.visits < 10 { return false; }
        let mut best = 0i32;
        let mut second = 0i32;
        for &ci in &root.children {
            let v = self.arena.get(ci).visits;
            if v > best { second = best; best = v; }
            else if v > second { second = v; }
        }
        second + sims_remaining < best
    }

    // Выбор листьев без кодирования: кодирование идёт отдельным параллельным
    // проходом прямо в общий буфер пачки.
    fn select_leaves(&mut self, parallel: usize) -> Vec<LeafEnc> {
        self.pending.clear();
        self.pending_boards.clear();
        let mut out = Vec::with_capacity(parallel);
        for _ in 0..parallel {
            if let Some(leaf) = self.select() {
                if self.arena.get(leaf).is_terminal { continue; }
                if self.pending.contains(&leaf) { continue; }
                self.apply_vloss(leaf, VIRTUAL_LOSS_V);
                let (leaf_board, history) = self.board_with_history_at(leaf);
                let rep_flags = if self.rep_search_perslot {
                    // Per-slot, matching training's get_board_tensor encoding.
                    self.history_reps_at(leaf, &history)
                } else {
                    // Legacy: only the current position (slot 0).
                    let mut rf = vec![false; history.len()];
                    if !history.is_empty() && self.rep_count_at_leaf(leaf, &leaf_board) >= 2 {
                        rf[0] = true;
                    }
                    rf
                };
                self.pending_boards.push(leaf_board);
                self.pending.push(leaf);
                out.push(LeafEnc { history, rep: rep_flags });
            }
        }
        out
    }

    // Inference results are applied via the flat-slice path below; the old
    // Vec<Vec<f32>>-based collect_leaves / apply_inference pair was unused
    // (Python drives the buffered flat path) and has been removed.

    // Version without Vec<Vec<f32>> — accepts flat policy slice
    fn apply_inference_flat(&mut self, pol_flat: &[f32], policy_size: usize,
                            values: &[f32], draws: &[f32], mlhs: &[f32], rng: &mut u64) {
        let pending = std::mem::take(&mut self.pending);
        let boards  = std::mem::take(&mut self.pending_boards);
        for (i, leaf) in pending.into_iter().enumerate() {
            if i >= values.len() { break; }
            self.apply_vloss(leaf, -VIRTUAL_LOSS_V);
            let is_root = leaf == self.root && self.add_dirichlet;
            let was_unexpanded = !self.arena.get(leaf).is_expanded;
            if was_unexpanded {
                let start = i * policy_size;
                let end = start + policy_size;
                if end <= pol_flat.len() {
                    if let Some(board) = boards.get(i) {
                        self.expand(leaf, board, &pol_flat[start..end], is_root, rng);
                    }
                }
            }
            let leaf_terminal = self.arena.get(leaf).is_terminal;
            let (v, d, m_ply) = if leaf_terminal {
                let n = self.arena.get(leaf);
                (n.wl, n.d, 0.0_f32)
            } else {
                let dv = if i < draws.len() { draws[i].clamp(0.0, 1.0) } else { 0.0 };
                let mv = if i < mlhs.len() { mlhs[i].clamp(0.0, 1.0) * MLH_PLY_NORM } else { 0.0 };
                (values[i], dv, mv)
            };
            self.backup(leaf, v, d, m_ply);
            if was_unexpanded && leaf_terminal {
                self.propagate_bounds_from(leaf);
            }
        }
    }

    /// Лучший корневой ход по правилу lc0 (search.cc:727 GetBestChildrenNoTemperature):
    /// СНАЧАЛА класс исхода, и только внутри класса — визиты. Доказанный мат
    /// набирает три посещения и по одним визитам проигрывает ходу, который
    /// крутили двести раз, — так терялось 9 доказанных выигрышей из 12.
    /// Среди выигрышей берётся кратчайший по m, среди проигрышей — длиннейший.
    /// Возвращает индекс политики или -1.
    fn best_move_idx(&self) -> i32 {
        let root = self.arena.get(self.root);
        if root.children.is_empty() { return -1; }
        // 2 = доказанный выигрыш, 1 = неизвестно, 0 = доказанный проигрыш
        let rank = |c: &MctsNode| -> u8 {
            if c.upper == -1 { 2 } else if c.lower == 1 { 0 } else { 1 }
        };
        // Если ничего не доказано — вернуть -1 и не вмешиваться: иначе подмена
        // затёрла бы выборку с температурой в дебюте.
        // Доказанный проигрыш одного из ходов — тоже не повод: вмешиваемся, только
        // если есть доказанный выигрыш или проиграно всё.
        let rs: Vec<u8> = root.children.iter().map(|&ci| rank(self.arena.get(ci))).collect();
        if !rs.contains(&2) && !rs.iter().all(|&r| r == 0) { return -1; }
        let mut best: Option<usize> = None;
        for &ci in &root.children {
            let b = match best { Some(b) => b, None => { best = Some(ci); continue } };
            let (c, o) = (self.arena.get(ci), self.arena.get(b));
            let (rc, ro) = (rank(c), rank(o));
            let better = if rc != ro { rc > ro }
                else if rc == 2 { c.m < o.m }              // кратчайший выигрыш
                else if rc == 0 { c.m > o.m }              // длиннейший проигрыш
                else if c.visits != o.visits { c.visits > o.visits }
                else if c.visits > 0 { -c.q() > -o.q() }
                else { c.prior > o.prior };
            if better { best = Some(ci); }
        }
        let c = self.arena.get(best.unwrap());
        let m = c.move_from_parent;
        let pv = m & 0b111;
        let pr = if pv == 0 { None } else { Some((pv - 1) as usize) };
        let idx = Board::move_to_idx((m >> 10) & 0x7F, (m >> 3) & 0x7F, pr, self.root_board.side);
        if idx < POLICY_SIZE_MCTS { idx as i32 } else { -1 }
    }

    fn get_policy_sparse(&self) -> (Vec<i32>, Vec<f32>) {
        let root = self.arena.get(self.root);
        let total: i32 = root.children.iter().map(|&ci| self.arena.get(ci).visits).sum();
        let mut idxs = Vec::with_capacity(root.children.len());
        let mut vals = Vec::with_capacity(root.children.len());
        if total > 0 {
            let side = self.root_board.side;
            for &ci in &root.children {
                let c = self.arena.get(ci);
                if c.visits <= 0 { continue; }
                let m = c.move_from_parent;
                let f = (m >> 10) & 0x7F;
                let t = (m >> 3) & 0x7F;
                let pv = m & 0b111;
                let p = if pv == 0 { None } else { Some((pv - 1) as usize) };
                // Canonical index (see Board::move_to_idx).
                let idx = Board::move_to_idx(f, t, p, side);
                if idx < POLICY_SIZE_MCTS {
                    idxs.push(idx as i32);
                    vals.push(c.visits as f32 / total as f32);
                }
            }
        }
        (idxs, vals)
    }

    /// Per-root-child stats for the Gumbel completed-Q policy
    /// target (read-only; does not touch the tree). Returns
    /// (policy_idxs, priors, visits, q_parent) where q_parent =
    /// -child.q() = value of THIS move from the side-to-move's
    /// POV (same sign convention as the value target / select()).
    /// Unvisited children have q_parent=0 and visits=0 → caller
    /// completes them with v_mix.
    fn get_root_children_stats(&self) -> (Vec<i32>, Vec<f32>, Vec<i32>, Vec<f32>) {
        let root = self.arena.get(self.root);
        let side = self.root_board.side;
        let n = root.children.len();
        let mut idxs = Vec::with_capacity(n);
        let mut priors = Vec::with_capacity(n);
        let mut visits = Vec::with_capacity(n);
        let mut qs = Vec::with_capacity(n);
        for &ci in &root.children {
            let c = self.arena.get(ci);
            let m = c.move_from_parent;
            let f = (m >> 10) & 0x7F;
            let t = (m >> 3) & 0x7F;
            let pv = m & 0b111;
            let p = if pv == 0 { None } else { Some((pv - 1) as usize) };
            let idx = Board::move_to_idx(f, t, p, side);
            if idx < POLICY_SIZE_MCTS {
                idxs.push(idx as i32);
                priors.push(c.prior);
                visits.push(c.visits);
                // -child.q(): value of the move in the parent's POV
                qs.push(-c.q());
            }
        }
        (idxs, priors, visits, qs)
    }

    fn get_policy(&self) -> Vec<f32> {
        let root = self.arena.get(self.root);
        let total: i32 = root.children.iter().map(|&ci| self.arena.get(ci).visits).sum();
        let mut pol = vec![0.0f32; POLICY_SIZE_MCTS];
        if total > 0 {
            let side = self.root_board.side;
            for &ci in &root.children {
                let c = self.arena.get(ci);
                let m = c.move_from_parent;
                let f = (m >> 10) & 0x7F;
                let t = (m >> 3) & 0x7F;
                let pv = m & 0b111;
                let p = if pv == 0 { None } else { Some((pv - 1) as usize) };
                // Canonical index (see Board::move_to_idx).
                let idx = Board::move_to_idx(f, t, p, side);
                if idx < POLICY_SIZE_MCTS { pol[idx] = c.visits as f32 / total as f32; }
            }
        }
        pol
    }

    fn is_over(&mut self) -> bool {
        if let Some(v) = self.over_cache { return v; }
        let v = self.is_over_uncached();
        self.over_cache = Some(v);
        v
    }

    fn is_over_uncached(&self) -> bool {
        if self.root_board.halfmove_clock >= 100 { return true; }
        if self.root_board.is_insufficient_material() { return true; }
        // Three-fold repetition: current position already in history (pushed in make_move),
        // 3-fold = this position occurred >= 3 times.
        let cur_hash = Self::board_hash(&self.root_board);
        let repeats = self.position_history.iter().filter(|&&h| h == cur_hash).count();
        if repeats >= 3 { return true; }
        self.root_board.gen_legal().is_empty()
    }

    fn root_value(&self) -> f32 {
        self.arena.get(self.root).wl
    }

    fn root_draw(&self) -> f32 {
        self.arena.get(self.root).d
    }

    // Recursively copies a subtree from self.arena into new_arena (without Board).
    fn copy_subtree(&self, old_idx: usize, new_arena: &mut Arena, new_parent: Option<usize>) -> usize {
        let old_node = self.arena.get(old_idx);
        let mut new_node = MctsNode::new(
            old_node.move_from_parent,
            old_node.prior,
            old_node.side,
            new_parent,
        );
        // Preserve all accumulated statistics and caches.
        new_node.visits        = old_node.visits;
        new_node.wl            = old_node.wl;
        new_node.d             = old_node.d;
        new_node.m             = old_node.m;
        new_node.is_expanded   = old_node.is_expanded;
        new_node.is_terminal   = old_node.is_terminal;
        new_node.terminal_kind = old_node.terminal_kind;
        new_node.lower         = old_node.lower;
        new_node.upper         = old_node.upper;
        new_node.position_hash = old_node.position_hash;
        let new_idx = new_arena.add(new_node);
        let children: Vec<usize> = old_node.children.clone();
        let mut new_children = Vec::with_capacity(children.len());
        for child_old in children {
            new_children.push(self.copy_subtree(child_old, new_arena, Some(new_idx)));
        }
        new_arena.get_mut(new_idx).children = new_children;
        new_idx
    }

    fn make_move(&mut self, m_int: u32) {
        // Apply move to root_board
        let pv = m_int & 0b111;
        let t  = (m_int >> 3) & 0x7F;
        let f  = (m_int >> 10) & 0x7F;
        let p  = if pv == 0 { None } else { Some((pv - 1) as usize) };
        self.root_board.apply_move(f, t, p);
        self.over_cache = None;
        let new_side = self.root_board.side as u8;

        let child_idx = self.arena.get(self.root).children.iter()
        .copied()
        .find(|&ci| self.arena.get(ci).move_from_parent == m_int);

        // Tree GC — copy only the needed subtree into a new arena.
        let mut new_arena = Arena::new(8192);
        self.root = if let Some(ci) = child_idx {
            self.copy_subtree(ci, &mut new_arena, None)
        } else {
            // Move was not in the tree — create root from scratch
            new_arena.add(MctsNode::new(m_int, 1.0, new_side, None))
        };
        self.arena = new_arena;
        // Accumulating tree reuse: record inherited visits —
        // new simulation budget will be counted on top of them.
        self.move_start_visits = self.arena.get(self.root).visits;
        self.pending.clear();
        self.pending_boards.clear();
        // Update history: on irreversible move (capture/pawn) old positions cannot repeat
        let new_hash = Self::board_hash(&self.root_board);
        if self.root_board.halfmove_clock == 0 {
            self.position_history.clear();
        }
        self.position_history.push(new_hash);
        // board history (LC0 history planes): push new position to front.
        self.root_history.insert(0, self.root_board.clone());
        if self.root_history.len() > HISTORY_LEN {
            self.root_history.truncate(HISTORY_LEN);
        }
        // LC0 EnsureNodeTwoFoldCorrectForDepth (search.cc:1532):
        // After root shift, revalidate path-dependent terminals.
        self.revalidate_after_root_shift();
    }

    /// Revalidate terminals after tree reuse (LC0 EnsureNodeTwoFoldCorrect):
    ///   - Natural terminals (checkmate/stalemate/50-move/insufficient) — permanent, keep.
    ///   - 2-fold terminals — recompute rep_count for the new path from ROOT.
    ///     If no longer a repetition → revert flag, re-expand.
    ///   - Bounds-prop terminals (terminal_kind=NONE+is_terminal=true) —
    ///     conservatively reset bounds (will be rediscovered by next simulations).
    fn revalidate_after_root_shift(&mut self) {
        let n_nodes = self.arena.nodes.len();
        for idx in 0..n_nodes {
            let (term, kind) = {
                let n = self.arena.get(idx);
                (n.is_terminal, n.terminal_kind)
            };
            if !term { continue; }
            if kind == TERMINAL_KIND_NATURAL { continue; }
            if kind == TERMINAL_KIND_TWOFOLD {
                // Reconstruct board + check for repetition
                let board = self.board_at(idx);
                if self.is_repetition_at_leaf(idx, &board) {
                    continue;  // still a repetition
                }
                // No longer a repetition — reset as leaf for re-expand.
                let n = self.arena.get_mut(idx);
                n.is_terminal = false;
                n.is_expanded = false;
                n.terminal_kind = TERMINAL_KIND_NONE;
                n.lower = -1;
                n.upper = 1;
                n.children.clear();
                // wl/d/visits preserved — will be refined by new simulations.
            } else {
                // kind == NONE + is_terminal=true → bounds-prop terminal.
                // Children preserved, reset flag, may be rediscovered next simulation.
                let n = self.arena.get_mut(idx);
                n.is_terminal = false;
                n.lower = -1;
                n.upper = 1;
            }
        }
        // The loop above only ERASES bounds. Without re-deriving them the search
        // forgets every mate it has already proven on each root shift and has to
        // prove it again from scratch. Walk up from every surviving proven
        // terminal so the parents get their bounds back (StickyEndgames).
        for idx in 0..n_nodes {
            let n = self.arena.get(idx);
            if n.is_terminal && n.terminal_kind != TERMINAL_KIND_NONE {
                self.propagate_bounds_from(idx);
            }
        }
    }

    /// Re-applies Dirichlet noise to priors of current root's children.
    /// Called after make_move with tree reuse — otherwise exploratory
    /// noise only applies on the FIRST move of the entire game.
    fn renoise_root(&mut self, rng: &mut u64) {
        let root_idx = self.root;
        let children: Vec<usize> = self.arena.get(root_idx).children.clone();
        let n = children.len();
        if n == 0 { return; }
        let dynamic_alpha = (10.0_f64 / n as f64).max(0.1);
        let noise = dirichlet_noise(dynamic_alpha, n, rng);
        for (i, ci) in children.iter().enumerate() {
            let p = self.arena.get(*ci).prior;
            let mixed = (1.0 - DIRICHLET_EPS_V as f32) * p
                      + DIRICHLET_EPS_V as f32 * noise[i] as f32;
            self.arena.get_mut(*ci).prior = mixed;
        }
        // Re-sort children by NEW prior (LC0 SortEdges semantics).
        // Without this, early-exit in select() operates on stale order.
        let mut pairs: Vec<(usize, f32)> = children.iter()
            .map(|&ci| (ci, self.arena.get(ci).prior))
            .collect();
        pairs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        self.arena.get_mut(root_idx).children = pairs.into_iter().map(|(ci, _)| ci).collect();
    }
}

/// RustMCTS — batched MCTS for N games simultaneously.
#[pyclass]
pub struct RustMCTS {
    games: Vec<SingleMcts>,
    parallel_sims: usize,
    rng: u64,
    /// Leaves collected per game in the last `collect_leaves` call. Python reads
    /// it via `get_current_batch_counts()` and hands it back to
    /// `apply_inference_buffered` so results land on the right games.
    leaf_counts: Vec<usize>,
}

#[pymethods]
impl RustMCTS {
    #[new]
    #[pyo3(signature = (engines, parallel_sims, seed = None))]
    pub fn new(engines: Vec<PyRef<CapablancaEngine>>, parallel_sims: usize,
               seed: Option<u64>) -> Self {
        let games = engines.iter().map(|e|
            SingleMcts::new_with_history(e.board.clone(), e.board_history.clone(),
                                         e.position_history.clone())
        ).collect();
        // Default: seed from system time, so parallel RustMCTS instances
        // (fsf/lagged create one object per game) don't get identical Dirichlet
        // noise. An explicit seed makes a run reproducible — without it two
        // self-play runs with the same Python seed still diverge, and no A/B
        // can tell a real change from noise.
        let seed = seed.unwrap_or_else(|| std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0xdeadbeefcafe1234u64))
            .wrapping_mul(0x9e3779b97f4a7c15)
            .wrapping_add(0xbf58476d1ce4e5b9);
        RustMCTS { games, parallel_sims, rng: seed, leaf_counts: Vec::new() }
    }

    /// Set the contempt factor on every per-game MCTS. 0.0 = standard play.
    /// Positive values make the search avoid draws; negative values welcome them.
    /// Takes effect on the next selection — accumulated wl/d stay valid.
    pub fn set_contempt(&mut self, contempt: f32) {
        for g in self.games.iter_mut() { g.contempt = contempt; }
    }

    /// Set the base CPuct on every per-game MCTS (default 1.745, lc0's tuned
    /// value for 8x8 chess). The logarithmic growth term is left alone.
    /// Takes effect on the next selection; accumulated statistics stay valid.
    pub fn set_c_puct(&mut self, c_puct: f32) {
        for g in self.games.iter_mut() { g.c_puct = c_puct; }
    }

    /// How pessimistically an UNVISITED child is scored: fpu = parent_q -
    /// reduction * sqrt(policy already visited). Low values make the search try
    /// every move (visits spread thin), high values make it trust the policy.
    /// Measured 2026-09-15: at the default 0.33 the root distribution is nearly
    /// flat — after 400 simulations the top move holds 14% of 28 — and search
    /// drifts away from moves the policy (which correlates +0.71 with a deep
    /// engine eval) prefers. Exposed so the trade-off can be matched, not guessed.
    pub fn set_fpu_reduction(&mut self, fpu: f32) {
        for g in self.games.iter_mut() { g.fpu_reduction = fpu; }
    }

    /// Toggle root Dirichlet noise across all per-game trees. False = pure
    /// deterministic policy (eval, FSF, lagged play). Default true (self-play).
    /// Existing root noise is not retracted — change applies to future root
    /// expansions and `make_move` shifts.
    pub fn set_add_dirichlet(&mut self, enabled: bool) {
        for g in self.games.iter_mut() { g.add_dirichlet = enabled; }
    }

    /// Toggle per-slot repetition planes during search (default false = legacy
    /// slot-0-only). True aligns search encoding with training's get_board_tensor.
    pub fn set_rep_search_perslot(&mut self, enabled: bool) {
        for g in self.games.iter_mut() { g.rep_search_perslot = enabled; }
    }

    /// Mark a game as done so `collect_leaves` stops walking it.
    ///
    /// Resignation, adjudication and the max-game-length cap are Python-side
    /// verdicts the board rules know nothing about; without this the tree keeps
    /// expanding dead games and their leaves eat GPU batch slots. Idempotent;
    /// out-of-range indices are ignored. Any pending virtual loss is drained so
    /// the abandoned tree is left in a consistent state.
    pub fn set_game_finished(&mut self, game_idx: usize) {
        if game_idx < self.games.len() && !self.games[game_idx].finished {
            self.games[game_idx].finished = true;
            self.drain_pending_vloss(game_idx, game_idx + 1);
        }
    }

    /// Restart one slot on a different game, keeping every other slot's tree.
    ///
    /// Self-play plays a batch of games in lockstep, so the batch lives as long
    /// as its longest game while the other slots stand empty. Freeing a slot for
    /// another game needs its tree thrown away and rebuilt from that game's
    /// position — rebuilding the whole `RustMCTS` instead would destroy the
    /// tree reuse of every other slot, which is worth 2-3x search quality.
    ///
    /// Per-game settings (contempt, c_puct, FPU, Dirichlet, repetition encoding)
    /// are carried over from the slot's previous occupant: they are properties of
    /// the run, not of the game.
    pub fn reset_game(&mut self, game_idx: usize, engine: PyRef<CapablancaEngine>) {
        if game_idx >= self.games.len() { return; }
        let old = &self.games[game_idx];
        let (contempt, c_puct, fpu, dirichlet, perslot) =
            (old.contempt, old.c_puct, old.fpu_reduction, old.add_dirichlet,
             old.rep_search_perslot);
        let mut fresh = SingleMcts::new_with_history(
            engine.board.clone(), engine.board_history.clone(),
            engine.position_history.clone());
        fresh.contempt = contempt;
        fresh.c_puct = c_puct;
        fresh.fpu_reduction = fpu;
        fresh.add_dirichlet = dirichlet;
        fresh.rep_search_perslot = perslot;
        self.games[game_idx] = fresh;
        if game_idx < self.leaf_counts.len() { self.leaf_counts[game_idx] = 0; }
    }

    /// Collects leaves for inference.
    /// Returns 2D NumPy array of shape (N, TOTAL_INPUT_PLANES*80) = (N, 11120) with history planes.
    /// target_sims_per_game = total simulations planned for each game
    /// (for honest sims_remaining estimation in best_move_is_decided).
    #[pyo3(signature = (target_sims_per_game=0))]
    pub fn collect_leaves<'py>(&mut self, py: Python<'py>, target_sims_per_game: i32) -> Bound<'py, PyArray2<f32>> {
        let cols = TOTAL_INPUT_PLANES * 80;
        let parallel = self.parallel_sims;
        let games = &mut self.games;
        let (per_game, flat) = py.detach(|| pool().install(|| {
            let per_game: Vec<Vec<LeafEnc>> = games.par_iter_mut().map(|game| {
                if game.finished || game.is_over() { return Vec::new(); }
                // Accumulating tree reuse: count remaining from sims DONE THIS MOVE,
                // not from full root.visits. Otherwise visits inherited via tree reuse
                // artificially deflate sims_remaining → best_move_is_decided cuts off search
                // prematurely ("choking"). target_sims_per_game=0 = don't use early-stop.
                let visits_so_far = game.arena.get(game.root).visits;
                if target_sims_per_game > 0 {
                    let sims_done_this_move = (visits_so_far - game.move_start_visits).max(0);
                    let sims_remaining = (target_sims_per_game - sims_done_this_move).max(0);
                    if game.best_move_is_decided(sims_remaining) { return Vec::new(); }
                }
                game.select_leaves(parallel)
            }).collect();
            let leaves: Vec<&LeafEnc> = per_game.iter().flatten().collect();
            let n = leaves.len() * cols;
            let mut flat: Vec<f32> = Vec::with_capacity(n);
            flat.spare_capacity_mut()[..n].par_chunks_mut(cols).zip(leaves.par_iter())
                .for_each(|(chunk, l)| {
                    chunk.fill(std::mem::MaybeUninit::new(0.0));
                    // SAFETY: весь кусок только что инициализирован.
                    let t: &mut [f32] = unsafe { &mut *(chunk as *mut [std::mem::MaybeUninit<f32>] as *mut [f32]) };
                    let b = &l.history[0];
                    boards_to_tensor_slice(t, &l.history, &l.rep, b.side, b.halfmove_clock, b.castling);
                });
            // SAFETY: все n элементов записаны выше.
            unsafe { flat.set_len(n); }
            (per_game, flat)
        }));
        let new_counts: Vec<usize> = per_game.iter().map(|v| v.len()).collect();
        let total: usize = new_counts.iter().sum();

        // Python reads these counts via get_current_batch_counts() right after
        // collect_leaves and passes them back into apply_inference_buffered, so
        // policies always land on the correct games.
        self.leaf_counts = new_counts;

        // Single tensor size = TOTAL_INPUT_PLANES * 80 (139 * 80 = 11120 with history planes).
        if total == 0 {
            Array2::<f32>::zeros((0, cols)).into_pyarray(py).into()
        } else {
            Array2::from_shape_vec((total, cols), flat)
            .expect("collect_leaves: shape mismatch")
            .into_pyarray(py)
            .into()
        }
    }

    /// Hashes of current pending leaves (8 bytes per leaf, in same order as collect_leaves).
    /// Used for NN transposition cache: position key = 64-bit hash,
    /// history-independent (LC0 kCacheHistoryLength=0). Previously Python cached by
    /// full tensor bytes (44KB key) — slow + same position with different history
    /// gave different keys → nearly 0% hit rate.
    pub fn get_leaf_hashes(&self) -> Vec<u64> {
        let mut hashes = Vec::new();
        for game in &self.games {
            for board in &game.pending_boards {
                hashes.push(compute_board_hash(board));
            }
        }
        hashes
    }

    /// Leaves collected per game in the batch `collect_leaves` just built.
    /// Python passes it straight back into `apply_inference_buffered`.
    pub fn get_current_batch_counts(&self) -> Vec<usize> {
        self.leaf_counts.clone()
    }

    /// Removes accumulated virtual_loss and clears pending for games in range [from, to).
    /// Needed on error paths: otherwise vloss would remain forever and poison the search.
    fn drain_pending_vloss(&mut self, from: usize, to: usize) {
        let end = to.min(self.games.len());
        for g in from..end {
            let game = &mut self.games[g];
            let pending = std::mem::take(&mut game.pending);
            game.pending_boards.clear();
            for leaf in pending {
                game.apply_vloss(leaf, -VIRTUAL_LOSS_V);
            }
        }
    }

    /// apply_inference with explicit batch_counts for correct double-buffering.
    pub fn apply_inference_buffered(
        &mut self,
        py: Python<'_>,
        policies: PyReadonlyArray2<f32>,
        values: PyReadonlyArray1<f32>,
        draws: PyReadonlyArray1<f32>,
        mlhs: PyReadonlyArray1<f32>,
        batch_counts: Vec<usize>,
    ) {
        let pol_flat    = policies.as_slice().expect("policies must be C-contiguous");
        let val         = values.as_slice().expect("values must be contiguous");
        let drw         = draws.as_slice().expect("draws must be contiguous");
        let mlh         = mlhs.as_slice().expect("mlhs must be contiguous");
        let shape       = policies.shape();
        let n_leaves    = shape[0];
        let policy_size = shape[1];
        let total: usize = batch_counts.iter().sum();

        if total != n_leaves || val.len() != n_leaves || drw.len() != n_leaves || mlh.len() != n_leaves {
            // Python/Rust state machine desync. Silent return would leave vloss
            // on pending leaves forever → search tree poisoned for the rest of the game.
            eprintln!(
                "apply_inference_buffered: size mismatch (batch_counts.sum={} n_leaves={} val.len={} drw.len={} mlh.len={}) — resetting vloss",
                total, n_leaves, val.len(), drw.len(), mlh.len()
            );
            let n = self.games.len();
            self.drain_pending_vloss(0, n);
            return;
        }

        let mut offset = 0;
        let mut break_at: Option<usize> = None;
        let mut jobs: Vec<Option<usize>> = vec![None; self.games.len()];
        for (g, &count) in batch_counts.iter().enumerate() {
            if count == 0 { continue; }
            let end   = (offset + count) * policy_size;
            if end > pol_flat.len() {
                eprintln!(
                    "apply_inference_buffered: pol_flat overflow at game {} (end={} > len={}) — resetting vloss for remaining",
                    g, end, pol_flat.len()
                );
                break_at = Some(g);
                break;
            }
            if g < jobs.len() { jobs[g] = Some(offset); }
            offset += count;
        }
        let run = |game: &mut SingleMcts, off: usize, count: usize, rng: &mut u64| {
            game.apply_inference_flat(
                &pol_flat[off * policy_size..(off + count) * policy_size], policy_size,
                &val[off..off + count], &drw[off..off + count], &mlh[off..off + count], rng,
            );
        };
        // Шум Дирихле берётся из общего rng только при раскрытии корня. Такие
        // партии идут последовательно в прежнем порядке — поток случайных чисел
        // тот же, что без параллелизма; остальным rng не нужен.
        let needs_rng = |game: &SingleMcts| game.add_dirichlet
            && !game.arena.get(game.root).is_expanded && game.pending.contains(&game.root);
        for g in 0..self.games.len() {
            if let Some(off) = jobs[g] {
                if needs_rng(&self.games[g]) {
                    run(&mut self.games[g], off, batch_counts[g], &mut self.rng);
                    jobs[g] = None;
                }
            }
        }
        let games = &mut self.games;
        py.detach(|| pool().install(|| {
            games.par_iter_mut().zip(jobs.par_iter()).enumerate().for_each(|(g, (game, job))| {
                if let Some(off) = *job {
                    let mut unused = 0x9e3779b97f4a7c15u64;
                    run(game, off, batch_counts[g], &mut unused);
                    debug_assert_eq!(unused, 0x9e3779b97f4a7c15u64);
                }
            });
        }));
        if let Some(g) = break_at {
            let n = self.games.len();
            self.drain_pending_vloss(g, n);
        }
    }

    /// Final policy vectors from visit counts.
    pub fn get_policies(&self) -> Vec<Vec<f32>> {
        self.games.iter().map(|g| g.get_policy()).collect()
    }

    /// Sparse final policy vectors from visit counts.
    ///
    /// Each entry is (policy_indices, visit_probs) for the root legal moves with
    /// non-zero visits. This is the self-play hot path: transferring 30-80
    /// floats per game is much cheaper than transferring a dense 7000-vector
    /// for every active game on every move.
    pub fn get_policies_sparse(&self) -> Vec<(Vec<i32>, Vec<f32>)> {
        self.games.iter().map(|g| g.get_policy_sparse()).collect()
    }

    /// Root value estimates (Q = P(W) - P(L)).
    pub fn get_values(&self) -> Vec<f32> {
        self.games.iter().map(|g| g.root_value()).collect()
    }

    /// Per-root-child stats for the Gumbel completed-Q policy target.
    /// One (policy_idxs, priors, visits, q_parent) tuple per game. Read-only.
    /// Лучший ход на КАЖДУЮ игру с учётом доказанных исходов. Цель обучения
    /// при этом остаётся распределением визитов — подменяется только сыгранный
    /// ход, как это делает книга стартов.
    pub fn get_best_moves(&self) -> Vec<i32> {
        self.games.iter().map(|g| g.best_move_idx()).collect()
    }

    /// Помечен ли корень терминальным (доказан границами) и границы детей:
    /// upper == -1 у ребёнка = ребёнок проигрывает = МЫ выигрываем этим ходом.
    pub fn get_root_proof(&self) -> Vec<(bool, Vec<i32>, Vec<i8>, Vec<i8>, Vec<i32>)> {
        self.games.iter().map(|g| {
            let r = g.arena.get(g.root);
            let mut idxs = Vec::new(); let mut lo = Vec::new();
            let mut up = Vec::new(); let mut vis = Vec::new();
            for &ci in &r.children {
                let c = g.arena.get(ci);
                let m = c.move_from_parent;
                let pv = m & 0b111;
                let pr = if pv == 0 { None } else { Some((pv - 1) as usize) };
                idxs.push(Board::move_to_idx((m >> 10) & 0x7F, (m >> 3) & 0x7F, pr,
                                             g.root_board.side) as i32);
                lo.push(c.lower); up.push(c.upper); vis.push(c.visits);
            }
            (r.is_terminal, idxs, lo, up, vis)
        }).collect()
    }

    /// Счётчики веток выхода select(): [терминал, нераскрытый, без детей].
    pub fn get_select_exits(&self) -> Vec<(u64, u64, u64)> {
        self.games.iter().map(|g| (g.dbg[0], g.dbg[1], g.dbg[2])).collect()
    }

    pub fn get_root_children_stats(&self) -> Vec<(Vec<i32>, Vec<f32>, Vec<i32>, Vec<f32>)> {
        self.games.iter().map(|g| g.get_root_children_stats()).collect()
    }

    /// Root draw probabilities (D = P(Draw)). Used for WDL-based resign:
    /// P(L) = (1 - Q - D) / 2 — more precise than Q threshold (distinguishes "sure draw" vs "loss").
    pub fn get_draws(&self) -> Vec<f32> {
        self.games.iter().map(|g| g.root_draw()).collect()
    }

    /// Game completion status.
    pub fn games_over(&mut self) -> Vec<bool> {
        self.games.iter_mut().map(|g| g.is_over()).collect()
    }

    /// Applies a move to a specific game (for tree reuse).
    /// After root shift — add fresh Dirichlet noise, otherwise exploration
    /// drops to zero starting from the 2nd half-move of the game.
    pub fn make_move(&mut self, game_idx: usize, m_int: u32) {
        if game_idx < self.games.len() {
            self.games[game_idx].make_move(m_int);
            // Re-noise only when the MCTS was constructed in self-play mode;
            // in eval/FSF/lagged add_dirichlet=false the new root should keep
            // a deterministic policy distribution.
            if self.games[game_idx].add_dirichlet {
                let rng = &mut self.rng;
                self.games[game_idx].renoise_root(rng);
            }
            // root changed → old snapshot is invalid
            self.games[game_idx].kld_reset();
        }
    }

    /// KLD-early-exit gate. Computes max KL(prev || curr) across all games
    /// and IMMEDIATELY saves current as new snapshot.
    ///
    /// Returns f32::INFINITY if some games have no snapshot — first call
    /// after make_move/init always returns +inf (Python should skip the gate
    /// on first check and only use results from the second+ call).
    ///
    /// All compute happens in Rust → marshalling cost = 1 float instead of 7000*N_games.
    pub fn kld_snapshot_and_check(&mut self) -> f32 {
        let mut max_kl = 0.0_f32;
        let mut has_prev = true;
        for g in &mut self.games {
            // Доигранные слоты пропускаем. Их корень терминален или без визитов,
            // а `kld_compute_gain` на таком возвращает бесконечность — и одна
            // законченная партия отключала ранний выход всей пачке до конца.
            if g.finished || g.is_over() { continue; }
            let kl = g.kld_compute_gain();
            if kl.is_infinite() {
                has_prev = false;
            } else if kl > max_kl {
                max_kl = kl;
            }
            g.kld_take_snapshot();
        }
        if has_prev { max_kl } else { f32::INFINITY }
    }

    /// Reset snapshots for all games. Needed manually if external code changed the root.
    pub fn kld_reset_all(&mut self) {
        for g in &mut self.games { g.kld_reset(); }
    }

    pub fn num_games(&self) -> usize { self.games.len() }
}
