// src/lib.rs — Capablanca Chess Engine (10x8 board)
//
// One rule set, two frontends: the pyo3 module below for training and tools,
// and the `capi` module (feature `capi`) for the native Qt6 GUI.
#[cfg(feature = "capi")]
pub mod capi;

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use numpy::{PyArray1, PyArray2, PyReadonlyArray2, PyReadonlyArray1, IntoPyArray, PyUntypedArrayMethods};
#[cfg(feature = "python")]
use ndarray::Array2;
#[cfg(feature = "python")]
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

// Knight/king attack tables, built once on first use.
use std::sync::OnceLock;

// One lock for both tables: init_attack_tables() builds them in a single pass.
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

// Lazy rays on an empty board, along DIRS. The first blocker is found with one
// instruction (tz/lz) instead of a step-by-step walk — that is half the cost of gen_legal.
const DIRS: [i32; 8] = [10, 1, 11, 9, -10, -1, -9, -11];  // the first 4 grow with the index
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

fn white_pawn_attacks(pawns: BB) -> BB { ((pawns & not_file_j()) << 11) | ((pawns & not_file_a()) << 9) }
fn black_pawn_attacks(pawns: BB) -> BB { ((pawns & not_file_j()) >> 9) | ((pawns & not_file_a()) >> 11) }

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

    /// Build a board from a FEN string: 8 ranks of 10 files, side, castling, en
    /// passant, clocks. Pieces: P N B R Q K A C (A = archbishop, C = chancellor).
    /// This is what makes variants with the same pieces but a different start
    /// position (Gothic/Trice's chess) playable.
    fn from_fen(fen: &str) -> Result<Board, String> {
        let mut it = fen.split_whitespace();
        let placement = it.next().ok_or("empty FEN")?;
        let side = match it.next().unwrap_or("w") {
            "w" | "W" => 0usize,
            "b" | "B" => 1usize,
            other => return Err(format!("bad side to move: {other}")),
        };
        let castling_s = it.next().unwrap_or("-");
        let ep_s = it.next().unwrap_or("-");
        let halfmove: u32 = match it.next() {
            Some(v) => v.parse().map_err(|_| format!("bad halfmove clock: {v}"))?,
            None => 0,
        };
        let fullmove: u32 = match it.next() {
            Some(v) => v.parse().map_err(|_| format!("bad fullmove number: {v}"))?,
            None => 1,
        };

        let ranks: Vec<&str> = placement.split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("expected 8 ranks, got {}", ranks.len()));
        }
        let mut b = Board {
            pieces: [[0; 8]; 2], side, castling: 0, ep_square: None,
            halfmove_clock: halfmove, fullmove,
        };
        for (i, rank_s) in ranks.iter().enumerate() {
            let rank = (7 - i) as u32;  // FEN starts at rank 8
            let mut file = 0u32;
            let mut chars = rank_s.chars().peekable();
            while let Some(ch) = chars.next() {
                if ch.is_ascii_digit() {
                    // A 10-file rank needs a two-digit skip ("10"): FEN's single
                    // digit convention cannot express a full empty rank here.
                    let mut n = ch.to_digit(10).unwrap();
                    while let Some(&nxt) = chars.peek() {
                        match nxt.to_digit(10) {
                            Some(d) => { n = n * 10 + d; chars.next(); }
                            None => break,
                        }
                    }
                    if n == 0 { return Err("zero skip in placement".into()); }
                    file += n;
                } else {
                    let (color, pt) = match ch {
                        'P' => (0usize, PAWN), 'N' => (0, KNIGHT), 'B' => (0, BISHOP),
                        'R' => (0, ROOK), 'Q' => (0, QUEEN), 'K' => (0, KING),
                        'A' => (0, ARCH), 'C' => (0, CHANC),
                        'p' => (1, PAWN), 'n' => (1, KNIGHT), 'b' => (1, BISHOP),
                        'r' => (1, ROOK), 'q' => (1, QUEEN), 'k' => (1, KING),
                        'a' => (1, ARCH), 'c' => (1, CHANC),
                        other => return Err(format!("unknown piece '{other}'")),
                    };
                    if file >= 10 { return Err(format!("rank {} is too long", rank + 1)); }
                    b.pieces[color][pt] |= 1u128 << ((rank * 10 + file) as usize);
                    file += 1;
                }
                if file > 10 { return Err(format!("rank {} is too long", rank + 1)); }
            }
            if file != 10 {
                return Err(format!("rank {} has {} files, expected 10", rank + 1, file));
            }
        }
        for ch in castling_s.chars() {
            match ch {
                '-' => {}
                'K' => b.castling |= 1 << 0,
                'Q' => b.castling |= 1 << 1,
                'k' => b.castling |= 1 << 2,
                'q' => b.castling |= 1 << 3,
                other => return Err(format!("unknown castling flag '{other}'")),
            }
        }
        if ep_s != "-" {
            let bytes = ep_s.as_bytes();
            if bytes.len() != 2 {
                return Err(format!("bad en-passant square: {ep_s}"));
            }
            let f = (bytes[0].to_ascii_lowercase() as u32).wrapping_sub('a' as u32);
            let r = (bytes[1] as u32).wrapping_sub('1' as u32);
            if f >= 10 || r >= 8 {
                return Err(format!("en-passant square off the board: {ep_s}"));
            }
            b.ep_square = Some((r * 10 + f) as u8);
        }
        for color in 0..2 {
            let kings = b.pieces[color][KING].count_ones();
            if kings != 1 {
                return Err(format!("{kings} kings for side {color}"));
            }
        }
        Ok(b)
    }

    /// FEN of the current position (placement, side, castling, ep, clocks).
    pub fn fen(&self) -> String {
        let mut s = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0u32;
            for file in 0..10 {
                let sq = rank * 10 + file;
                let mut placed: Option<char> = None;
                for color in 0..2 {
                    for pt in 0..8 {
                        if self.pieces[color][pt] & (1u128 << sq) != 0 {
                            let ch = match pt {
                                PAWN => 'p', KNIGHT => 'n', BISHOP => 'b', ROOK => 'r',
                                QUEEN => 'q', KING => 'k', ARCH => 'a', CHANC => 'c',
                                _ => '?',
                            };
                            placed = Some(if color == 0 { ch.to_ascii_uppercase() } else { ch });
                        }
                    }
                }
                match placed {
                    Some(ch) => {
                        if empty > 0 { s.push_str(&empty.to_string()); empty = 0; }
                        s.push(ch);
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 { s.push_str(&empty.to_string()); }
            if rank > 0 { s.push('/'); }
        }
        s.push(' ');
        s.push(if self.side == 0 { 'w' } else { 'b' });
        s.push(' ');
        let mut cast = String::new();
        if self.castling & 1 != 0 { cast.push('K'); }
        if self.castling & 2 != 0 { cast.push('Q'); }
        if self.castling & 4 != 0 { cast.push('k'); }
        if self.castling & 8 != 0 { cast.push('q'); }
        s.push_str(if cast.is_empty() { "-" } else { &cast });
        s.push(' ');
        match self.ep_square {
            Some(sq) => {
                s.push((b'a' + sq % 10) as char);
                s.push((b'1' + sq / 10) as char);
            }
            None => s.push('-'),
        }
        s.push_str(&format!(" {} {}", self.halfmove_clock, self.fullmove));
        s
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

    // Equivalent to `pieces[color][KING] & attacks_by(1 - color) != 0`, but the rays
    // start from the king rather than from all enemy pieces (attacks are symmetric).
    fn in_check(&self, color: usize) -> bool {
        let kings = self.pieces[color][KING];
        if kings == 0 { return false; }
        Self::attacked_by_set(&self.pieces[1 - color], 1 - color, kings, self.occupancy(), !0)
    }

    // Does side `them` (only pieces of type `t` on squares in `keep`) attack
    // any square from `targets` given occupancy `occ`.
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

    // The same answer as `clone + apply_move + !in_check(side)`, without copying the board.
    // Castling and en passant remove more than one piece — for those the
    // honest path through apply_move remains.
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
            let cap_r = ((pawns & not_file_j()) << 11) & their_pieces;
            let cap_l = ((pawns & not_file_a()) << 9)  & their_pieces;
            for to in bb_iter(push1) { add_pawn_move(to - 10, to, us, &mut moves); }
            for to in bb_iter(push2) { moves.push((to - 20, to, None)); }
            // Separate loops: two pawns can attack the same square, with OR a move would be lost
            for to in bb_iter(cap_r) { add_pawn_move(to - 11, to, us, &mut moves); }
            for to in bb_iter(cap_l) { add_pawn_move(to - 9, to, us, &mut moves); }
            if let Some(ep) = self.ep_square {
                let attackers = ((1u128 << ep >> 11) & not_file_j() | (1u128 << ep >> 9) & not_file_a()) & pawns;
                for from in bb_iter(attackers) { moves.push((from, ep as u32, None)); }
            }
        } else {
            let push1 = (pawns >> 10) & empty;
            let push2 = ((pawns & rank_mask(6)) >> 10 & empty) >> 10 & empty;
            let cap_r = ((pawns & not_file_j()) >> 9)  & their_pieces;
            let cap_l = ((pawns & not_file_a()) >> 11) & their_pieces;
            for to in bb_iter(push1) { add_pawn_move(to + 10, to, us, &mut moves); }
            for to in bb_iter(push2) { moves.push((to + 20, to, None)); }
            // Separate loops: two pawns can attack the same square, with OR a move would be lost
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
        // King f(5) moves 3 squares: to i(8) (rook j→h) or to c(2) (rook a→d).
        // g,h,i / b,c,d,e must be empty; f and the squares passed must not be attacked.
        let us = self.side;
        if self.castling & (3 << (us * 2)) == 0 { return; }
        let back_rank = if us == 0 { 0u32 } else { 7u32 };
        let b = back_rank * 10;
        let king_sq = b + 5;
        if self.pieces[us][KING] & (1u128 << king_sq) == 0 { return; }
        let occ = self.occupancy();
        let opp_att = self.attacks_by(1 - us);
        if opp_att & (1u128 << king_sq) != 0 { return; }

        // Short
        if self.castling & (1 << (us * 2)) != 0 {
            let must_empty = (1u128 << (b+6)) | (1u128 << (b+7)) | (1u128 << (b+8));
            let king_path  = (1u128 << (b+6)) | (1u128 << (b+7)) | (1u128 << (b+8));
            let rook_ok = self.pieces[us][ROOK] & (1u128 << (b+9)) != 0;
            if occ & must_empty == 0 && rook_ok && opp_att & king_path == 0 {
                moves.push((king_sq, b + 8, None));
            }
        }

        // Long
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
        debug_assert!(from < 80 && to < 80, "move squares must be on the 10x8 board");
        let us = self.side; let them = 1 - us;
        let from_bb = 1u128 << from; let to_bb = 1u128 << to;
        // compute is_capture before clearing pieces[them]
        let is_capture = self.all_pieces(them) & to_bb != 0;
        let mut moving_piece = None;
        for p in 0..8 {
            if self.pieces[us][p] & from_bb != 0 {
                moving_piece = Some(p);
                break;
            }
        }
        let moving_piece = moving_piece.expect("apply_move requires our own piece on `from`");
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
                // Short: rook j→h
                if to == back + 8 {
                    self.pieces[us][ROOK] &= !(1u128 << (back + 9));
                    self.pieces[us][ROOK] |=   1u128 << (back + 7);
                }
                // Long: rook a→d
                else if to == back + 2 {
                    self.pieces[us][ROOK] &= !(1u128 << (back + 0));
                    self.pieces[us][ROOK] |=   1u128 << (back + 3);
                }
            }
            self.castling &= !(3 << (us * 2));
        }
        // Bits as in gen_castling: us*2 = short (rook 9 / 79), us*2+1 = long (rook 0 / 70)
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

    /// Draw by material. A pawn, rook, queen, archbishop or chancellor on either
    /// side — not a draw. A draw only with light pieces alone: K vs K,
    /// K+minor vs K, K+minor vs K+minor, K+NN vs K, K+BB of one colour vs K.
    fn is_insufficient_material(&self) -> bool {
        for c in 0..2 {
            if self.pieces[c][PAWN]  != 0 { return false; }
            if self.pieces[c][ROOK]  != 0 { return false; }
            if self.pieces[c][QUEEN] != 0 { return false; }
            if self.pieces[c][ARCH]  != 0 { return false; }
            if self.pieces[c][CHANC] != 0 { return false; }
        }

        // Only kings and light pieces are left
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
            // K+N+N vs K: two knights do not force mate
            (2, 0) if w_knights == 2 => true,
            (0, 2) if b_knights == 2 => true,
            // K+B+B of one colour vs K: the bare king hides on the other colour.
            // Bishops of different colours do mate and fall into `false`.
            (2, 0) if w_bishops == 2 && bishops_same_color(self.pieces[0][BISHOP]) => true,
            (0, 2) if b_bishops == 2 && bishops_same_color(self.pieces[1][BISHOP]) => true,
            // K+minor vs K+minor
            (1, 1) => true,
            _ => false,
        }
    }

    fn material_balance(&self) -> i32 {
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

    /// Move index in the policy vector in CANONICAL coordinates: for Black
    /// from/to are pre-mirrored vertically.
    fn move_to_idx(from: u32, to: u32, promo: Option<usize>, side: usize) -> usize {
        let (f, t) = if side == 1 { (flip_sq(from), flip_sq(to)) } else { (from, to) };
        match promo {
            None => (f * 80 + t) as usize,
            Some(p) => {
                let pi = match p { QUEEN => 0, ROOK => 1, BISHOP => 2, KNIGHT => 3, ARCH => 4, CHANC => 5, _ => 0 };
                // file_from is needed to distinguish two pawns on adjacent files
                // going to the same promotion square. Maximum 6400 + 99*6 + 5 = 6999.
                let base = ((f % 10) * 10 + (t % 10)) as usize;
                6400 + base * 6 + pi
            }
        }
    }
}

/// True if all bishops in `bb` stand on one square colour; colour = parity of
/// rank + file (rank = sq/10, file = sq%10). Empty or single sets count as same.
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

/// Vertical flip of a square: rank r → 7-r, file kept. Gives the canonical view
/// from the side to move (LC0 board.Mirror()).
#[inline]
fn flip_sq(sq: u32) -> u32 { (7 - sq / 10) * 10 + (sq % 10) }

/// Vertical flip of a whole bitboard (same mapping as `flip_sq`).
fn flip_bb(bb: BB) -> BB {
    let mut out: BB = 0;
    for r in 0..8u32 { out |= ((bb >> (10 * r)) & 0x3FF) << (10 * (7 - r)); }
    out
}

// ─── HISTORY PLANES (LC0 encoder.cc) ────────────────────────────────────────
// The network sees the current position plus 7 previous → 8 slots.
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

/// Encode position history into NN input planes.
/// history[0] = current position, history[i] = i plies back; missing slots stay zero.
/// `current_side` fixes the canonical flip of ALL slots (relative to the side
/// to move in the CURRENT position). `rep_flags[i]` = slot i is a repetition.
fn boards_to_tensor(history: &[Board], rep_flags: &[bool],
                    current_side: usize, halfmove: u32, castling: u8) -> Vec<f32> {
    let mut out = Vec::new();
    boards_to_tensor_into(&mut out, history, rep_flags, current_side, halfmove, castling);
    out
}

/// Same encoding as `boards_to_tensor`, appended onto `out` instead of a fresh Vec.
fn boards_to_tensor_into(out: &mut Vec<f32>, history: &[Board], rep_flags: &[bool],
                         current_side: usize, halfmove: u32, castling: u8) {
    let base0 = out.len();
    out.resize(base0 + TOTAL_INPUT_PLANES * 80, 0.0);
    boards_to_tensor_slice(&mut out[base0..], history, rep_flags, current_side, halfmove, castling);
}

/// `t` must be zeroed beforehand: only non-zero values are written.
fn boards_to_tensor_slice(t: &mut [f32], history: &[Board], rep_flags: &[bool],
                          current_side: usize, halfmove: u32, castling: u8) {
    let t = &mut t[..TOTAL_INPUT_PLANES * 80];
    let do_flip = current_side == 1;

    for h in 0..HISTORY_LEN {
        if h >= history.len() { break; }
        let board = &history[h];
        // "Ours" = side to move in the CURRENT position, for every slot.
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

// legal_cache: legal moves of the current position, computed once and reset
// only in make_move_int().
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

#[cfg_attr(feature = "python", pyclass(from_py_object))]
#[derive(Clone)]
pub struct CapablancaEngine {
    board: Board,
    legal_cache: Option<Vec<(u32, u32, Option<usize>)>>,
    position_history: Vec<u64>,
    // Last HISTORY_LEN boards, [0] = current, [1] = one ply back; feeds the history planes.
    board_history: Vec<Board>,
}

impl CapablancaEngine {
    fn ensure_legal_cache(&mut self) {
        if self.legal_cache.is_none() {
            self.legal_cache = Some(self.board.gen_legal());
        }
    }

    /// Per slot of board_history: true if that position's hash occurs more than once
    /// in position_history. position_history is cleared on irreversible moves, so
    /// slots from before the last capture/pawn move are never flagged.
    fn rep_flags(&self) -> Vec<bool> {
        self.board_history.iter().map(|b| {
            let h = compute_board_hash(b);
            let count = self.position_history.iter().filter(|&&x| x == h).count();
            count > 1
        }).collect()
    }
}

impl CapablancaEngine {
    pub fn new() -> Self {
        let board = Board::start();
        let h = compute_board_hash(&board);
        CapablancaEngine {
            board: board.clone(),
            legal_cache: None,
            position_history: vec![h],
            board_history: vec![board],
        }
    }

    /// Build an engine from a FEN: variants whose only difference from
    /// Capablanca chess is the starting position (Gothic / Trice's chess).
    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let board = Board::from_fen(fen)?;
        let h = compute_board_hash(&board);
        Ok(CapablancaEngine {
            board: board.clone(),
            legal_cache: None,
            position_history: vec![h],
            board_history: vec![board],
        })
    }

    /// FEN of the current position.
    pub fn fen(&self) -> String { self.board.fen() }
}

#[cfg_attr(feature = "python", pymethods)]
impl CapablancaEngine {
    /// Python constructor. `#[new]` is a pyo3 helper attribute and only parses
    /// inside `#[pymethods]`, so the item is compiled out of native builds and
    /// the real constructor stays in the plain impl above.
    #[cfg(feature = "python")]
    #[new]
    fn py_new() -> Self { Self::new() }

    #[cfg(feature = "python")]
    #[staticmethod]
    #[pyo3(name = "from_fen")]
    fn py_from_fen(fen: &str) -> PyResult<Self> {
        Self::from_fen(fen).map_err(pyo3::exceptions::PyValueError::new_err)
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
    /// A NumPy array, not a list: the list form boxed 11120 floats per call
    /// (~230 us) and every caller converted it to np.array anyway.
    #[cfg(feature = "python")]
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
        if f >= 80 || t >= 80 { return false; }
        let p = if p_val == 0 { None } else { Some((p_val - 1) as usize) };
        self.ensure_legal_cache();
        if !self.legal_cache.as_ref().unwrap().iter()
            .any(|&(lf, lt, lp)| (lf, lt, lp) == (f, t, p)) {
            return false;
        }
        self.board.apply_move(f, t, p);
        self.legal_cache = None; // reset cache after move
        // Irreversible move (halfmove_clock=0): earlier positions can't repeat.
        if self.board.halfmove_clock == 0 {
            self.position_history.clear();
        }
        self.position_history.push(compute_board_hash(&self.board));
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

    /// Why the game is drawn: 0 stalemate, 1 the 50-move rule, 2 threefold
    /// repetition, 3 insufficient material, -1 not a draw (mate or game not over).
    ///
    /// Same order as game_result: no legal moves first (a mate on the 100th
    /// half-move still wins), then the clock, material, repetition.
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

    /// Material verdict from White's POV: ±1.0 at a balance of ≥8 (an
    /// archbishop is 8, a chancellor 10), ±0.5 at 4-7, 0.0 at ≤3.
    pub fn material_result(&self) -> f32 {
        let balance = self.board.material_balance();
        if balance >= 8  { return  1.0; }
        if balance <= -8 { return -1.0; }
        if balance > 3  { return  0.5; }
        if balance < -3 { return -0.5; }
        0.0
    }

    /// Early adjudication of a decided game (Lc0 TournamentManager::Adjudicate
    /// style). Result from WHITE's POV (+1 / -1), or None unless all hold:
    ///   - material balance ≥ 8 pawn-equivalents (an Archbishop / Rook+ up)
    ///   - ≥ 20 ply (10 moves) with no capture or pawn move (halfmove_clock)
    ///   - ≥ 15 full moves played (out of the opening)
    /// Opt-in on the Python side (cfg.adjudicate), off by default.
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

/// Verdict of the insufficient-material rule on an ARBITRARY material setup.
///
/// The engine can only reach positions by playing moves from the start, so the
/// rule was untestable on endgames it never walks into (a lone archbishop, three
/// same-coloured bishops). This takes the pieces directly — `(piece, square)`
/// pairs, square = rank*10 + file — and runs the very same code the game uses,
/// so what is checked here is the rule itself, not a copy of it.
#[cfg(feature = "python")]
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

#[cfg(feature = "python")]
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
        // Random games: the fast rays, in_check and gen_legal must match
        // the step-by-step references, including move order (it drives
        // child sorting on equal priors).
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
        // Plane flip: fast row shift against a per-square one.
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
        // Start: 20 pawn moves + 4 knight moves = 24 (archbishop and chancellor are locked in)
        assert!(legal.len() >= 20, "Too few legal moves at startpos: {}", legal.len());
        assert!(legal.len() <= 50, "Too many legal moves at startpos: {}", legal.len());
        println!("Legal moves at start: {}", legal.len());
    }

    #[test]
    fn test_fen_roundtrip_and_legal_moves() {
        let capa = "rnabqkbcnr/pppppppppp/10/10/10/10/PPPPPPPPPP/RNABQKBCNR w KQkq - 0 1";
        let goth = "rnbqckabnr/pppppppppp/10/10/10/10/PPPPPPPPPP/RNBQCKABNR w KQkq - 0 1";
        for fen in [capa, goth] {
            let b = Board::from_fen(fen).unwrap_or_else(|e| panic!("{fen}: {e}"));
            assert_eq!(b.fen(), fen, "round trip");
            assert_eq!(b.castling, 0b1111);
            assert!(!b.in_check(0) && !b.in_check(1));
            // 20 pawn moves + 4 knight moves + 2 archbishop + 2 chancellor.
            assert_eq!(b.gen_legal().len(), 28, "legal moves from {fen}");
        }
        let start = Board::start();
        let g = Board::from_fen(goth).unwrap();
        assert_eq!(start.fen(), capa);
        assert_ne!(start.pieces[0][BISHOP], g.pieces[0][BISHOP]);
        assert_ne!(start.pieces[0][CHANC], g.pieces[0][CHANC]);
        assert_ne!(start.pieces[0][ARCH], g.pieces[0][ARCH]);
    }

    #[test]
    fn test_fen_rejects_bad_input() {
        let bad = [
            "rnbqckabnr/pppppppppp/10/10/10/10/PPPPPPPPPP w KQkq - 0 1", // 7 ranks
            "rnbqckabnr/pppppppppp/10/10/10/10/PPPPPPPPPP/RNBQCKABN w KQkq - 0 1", // short rank
            "rnbqckabnr/pppppppppp/10/10/10/10/PPPPPPPPPP/RNBQCKABNR x KQkq - 0 1", // bad side
            "rnbqckabnr/pppppppppp/10/10/10/10/PPPPPPPPPP/RNBQCKABNX w KQkq - 0 1", // bad piece
            "rnbqckabnr/pppppppppp/10/10/10/10/PPPPPPPPPP/RNBQCKABNR w KQkq z9 0 1", // bad ep
        ];
        for fen in bad {
            assert!(Board::from_fen(fen).is_err(), "accepted bad FEN: {fen}");
        }
        // No kings: rejected, because a playable position needs one per side.
        assert!(Board::from_fen("10/10/10/10/10/10/10/10 w - - 0 1").is_err());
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
        // The en-passant target is the SKIPPED square, not the pawn's origin.
        // White B2(11) -> B4(31): ep = B3(21).
        let mut bw = Board { pieces: [[0; 8]; 2], side: 0, castling: 0,
            ep_square: None, halfmove_clock: 0, fullmove: 1 };
        bw.pieces[0][PAWN] = 1u128 << 11;
        bw.apply_move(11, 31, None);
        assert_eq!(bw.ep_square, Some(21),
            "white double push B2->B4 must set ep=B3(21) (skipped square)");
        // Black B7(61) -> B5(41): ep = B6(51).
        let mut bb = Board { pieces: [[0; 8]; 2], side: 1, castling: 0,
            ep_square: None, halfmove_clock: 0, fullmove: 1 };
        bb.pieces[1][PAWN] = 1u128 << 61;
        bb.apply_move(61, 41, None);
        assert_eq!(bb.ep_square, Some(51),
            "black double push B7->B5 must set ep=B6(51) (skipped square), not origin 61");
    }

    #[test]
    fn test_dirichlet_gamma_no_nan_low_alpha() {
        // sample_gamma must not give NaN for alpha < 1/3 (Marsaglia-Tsang domain);
        // low alphas as in self-play: dynamic_alpha = (10/n).max(0.1).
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

    #[test]
    fn test_make_move_int_rejects_illegal_moves() {
        let mut eng = CapablancaEngine::new();
        let before = eng.board.clone();
        // Empty e5→e6 must not fabricate a pawn.
        assert!(!eng.make_move_int((44 << 10) | (54 << 3)));
        assert!(!eng.make_move_int((100 << 10) | (80 << 3)));
        assert_eq!(eng.board.pieces, before.pieces);
        assert_eq!(eng.board.side, before.side);
        let legal = eng.get_legal_moves_int();
        assert!(eng.make_move_int(legal[0]));
    }

    #[test]
    fn test_fpu_ignores_virtual_loss() {
        let mut mcts = SingleMcts::new(Board::start());
        let root = mcts.root;
        let visited = mcts.arena.add(MctsNode::new(1 << 10, 0.5, 1, Some(root)));
        let unvisited = mcts.arena.add(MctsNode::new(2 << 10, 0.5, 1, Some(root)));
        mcts.arena.get_mut(visited).visits = 10;
        {
            let r = mcts.arena.get_mut(root);
            r.children = vec![visited, unvisited];
            r.is_expanded = true;
            r.visits = 20;
            r.wl = -0.25;
        }
        let before = mcts.fpu_at(root);
        mcts.arena.get_mut(root).virtual_loss = 3 * VIRTUAL_LOSS_V;
        let after = mcts.fpu_at(root);
        assert_eq!(before, after, "in-flight leaves must not change the FPU baseline");
        assert!(mcts.arena.get(root).q() != mcts.arena.get(root).wl,
            "the test itself must have active virtual loss");
    }

    #[test]
    fn test_gumbel_stats_use_raw_network_priors() {
        let mut mcts = SingleMcts::new(Board::start());
        let root = mcts.root;
        let board = mcts.root_board.clone();
        let policy = vec![1.0f32; POLICY_SIZE_MCTS];
        let mut rng = 0x1234_5678_9abc_def0;
        mcts.expand(root, &board, &policy, true, &mut rng);
        let n = mcts.arena.get(root).children.len();
        let (_, raw, _, _) = mcts.get_root_children_stats();
        assert_eq!(raw.len(), n);
        assert!(raw.iter().all(|p| (*p - 1.0 / n as f32).abs() < 1e-6),
            "Gumbel targets must not learn the per-run Dirichlet sample");
        assert!(mcts.arena.get(root).children.iter().any(|&ci| {
            (mcts.arena.get(ci).prior - 1.0 / n as f32).abs() > 1e-6
        }), "the test itself must have noisy selection priors");
    }

    #[test]
    fn test_proven_root_does_not_accumulate_empty_visits() {
        let mut mcts = SingleMcts::new(Board::start());
        let root = mcts.root;
        {
            let r = mcts.arena.get_mut(root);
            r.is_terminal = true;
            r.is_expanded = true;
            r.visits = 7;
            r.wl = 1.0;
        }
        assert!(mcts.select_leaves(8).is_empty());
        assert_eq!(mcts.arena.get(root).visits, 7);
    }

    #[test]
    fn test_new_root_always_gets_position_hash() {
        let mut mcts = SingleMcts::new(Board::start());
        let m = (1 << 10) | (22 << 3);  // Nb1-c3, deliberately absent from the tree
        mcts.make_move(m);
        assert_eq!(mcts.arena.get(mcts.root).position_hash,
                   compute_board_hash(&mcts.root_board));
    }

    #[test]
    fn test_best_move_is_decided_respects_new_sims_and_disable() {
        let mut mcts = SingleMcts::new(Board::start());
        let root = mcts.root;
        let c0 = mcts.arena.add(MctsNode::new(0, 0.6, 0, Some(root)));
        let c1 = mcts.arena.add(MctsNode::new(0, 0.4, 0, Some(root)));
        mcts.arena.get_mut(c0).visits = 100;
        mcts.arena.get_mut(c1).visits = 5;
        {
            let r = mcts.arena.get_mut(root);
            r.is_expanded = true;
            r.children = vec![c0, c1];
            r.visits = 105;
        }
        mcts.move_start_visits = 105;  // all 105 visits inherited from tree reuse
        assert!(mcts.can_search(50, 0), "0 new sims must not trigger early stop");

        mcts.arena.get_mut(root).visits = 120;  // 15 new sims done, 35 remaining
        assert!(!mcts.can_search(50, 0), "decided after >=10 new sims when second+rem < best");
        assert!(mcts.can_search(50, 30), "min_sims_for_decided=30 must block early stop at 15");
        assert!(mcts.can_search(50, -1), "negative min_sims_for_decided disables early stop");
    }

    #[test]
    fn test_eval_cache_hits_and_clears() {
        let cache = EvalCache::new(256);
        assert!(cache.is_enabled());
        let b = Board::start();
        let h = compute_board_hash(&b);
        assert!(cache.get(h).is_none());
        cache.insert(h, CachedEval { priors: vec![0.5, 0.5], q_priors: None, v: 0.25, d: 0.1, m_ply: 40.0, err: 0.5 });
        let hit = cache.get(h).expect("cache should hit");
        assert!((hit.v - 0.25).abs() < 1e-6);
        assert!((hit.err - 0.5).abs() < 1e-6);
        assert_eq!(cache.stats(), (1, 1));
        cache.clear();
        assert_eq!(cache.stats(), (0, 0));
        assert!(cache.get(h).is_none());
    }

    #[test]
    fn test_forced_playouts_pruning_reduces_noisy_visits() {
        let mut mcts = SingleMcts::new(Board::start());
        mcts.add_dirichlet = true;
        mcts.forced_playouts_k = 2.0;
        let root = mcts.root;
        let c0 = mcts.arena.add(MctsNode::new(1 << 10, 0.5, 0, Some(root)));
        let c1 = mcts.arena.add(MctsNode::new(2 << 10, 0.1, 0, Some(root)));
        let c2 = mcts.arena.add(MctsNode::new(3 << 10, 0.05, 0, Some(root)));
        {
            let best = mcts.arena.get_mut(c0);
            best.visits = 300;
            best.wl = -0.3; // child POV => parent q = +0.3
        }
        {
            let noisy = mcts.arena.get_mut(c1);
            noisy.visits = 10;
            noisy.wl = 0.2; // child POV => parent q = -0.2 (bad move)
        }
        {
            let one_visit = mcts.arena.get_mut(c2);
            one_visit.visits = 1;
            one_visit.wl = 0.0;
        }
        {
            let r = mcts.arena.get_mut(root);
            r.is_expanded = true;
            r.children = vec![c0, c1, c2];
            r.visits = 311;
        }
        let pruned = mcts.root_policy_visits();
        assert_eq!(pruned[0], (c0, 300));
        // 1-visit child must be pruned completely; bad c1 must lose forced visits.
        assert!(!pruned.iter().any(|&(ci, _)| ci == c2));
        let c1_kept = pruned.iter().find(|&&(ci, _)| ci == c1).map(|&(_, v)| v).unwrap_or(0);
        assert!(c1_kept < 10, "expected c1 visits < 10 after pruning, got {c1_kept}");
    }

    #[test]
    fn test_kld_compute_gain_fast_and_reordered_paths() {
        let mut mcts = SingleMcts::new(Board::start());
        let root = mcts.root;
        let c0 = mcts.arena.add(MctsNode::new(1 << 10, 0.7, 1, Some(root)));
        let c1 = mcts.arena.add(MctsNode::new(2 << 10, 0.3, 1, Some(root)));
        mcts.arena.get_mut(c0).visits = 30;
        mcts.arena.get_mut(c1).visits = 10;
        {
            let r = mcts.arena.get_mut(root);
            r.is_expanded = true;
            r.children = vec![c0, c1];
            r.visits = 40;
        }
        mcts.kld_take_snapshot();

        mcts.arena.get_mut(c0).visits = 50;
        mcts.arena.get_mut(c1).visits = 30;
        let expected_kl = {
            let eps = 1e-8_f32;
            let p0 = 30.0 / 40.0;
            let p1 = 10.0 / 40.0;
            let q0 = 50.0 / 80.0;
            let q1 = 30.0 / 80.0;
            p0 * ((p0 + eps).ln() - (q0 + eps).ln()) + p1 * ((p1 + eps).ln() - (q1 + eps).ln())
        };
        let kl_fast = mcts.kld_compute_gain();
        assert!((kl_fast - expected_kl).abs() < 1e-6, "fast path KL {kl_fast} != {expected_kl}");

        // Reorder children to exercise fallback lookup.
        mcts.arena.get_mut(root).children = vec![c1, c0];
        let kl_fallback = mcts.kld_compute_gain();
        assert!((kl_fallback - expected_kl).abs() < 1e-6, "fallback KL {kl_fallback} != {expected_kl}");
    }

    #[test]
    fn test_revalidate_twofold_uses_position_hash() {
        let mut mcts = SingleMcts::new(Board::start());
        let root = mcts.root;
        let root_hash = mcts.arena.get(root).position_hash;

        // Node still repeating an ancestor inside the tree (root_hash).
        let keep_node = mcts.arena.add(MctsNode::new(1 << 10, 0.5, 1, Some(root)));
        {
            let n = mcts.arena.get_mut(keep_node);
            n.is_terminal = true;
            n.is_expanded = true;
            n.terminal_kind = TERMINAL_KIND_TWOFOLD;
            n.position_hash = root_hash;
            n.lower = 0;
            n.upper = 0;
        }

        // Node whose hash no longer repeats anything in tree or position_history.
        let reset_node = mcts.arena.add(MctsNode::new(2 << 10, 0.5, 1, Some(root)));
        {
            let n = mcts.arena.get_mut(reset_node);
            n.is_terminal = true;
            n.is_expanded = true;
            n.terminal_kind = TERMINAL_KIND_TWOFOLD;
            n.position_hash = root_hash ^ 0x1234_5678_9abc_def0;
            n.lower = 0;
            n.upper = 0;
        }

        mcts.arena.get_mut(root).children = vec![keep_node, reset_node];
        mcts.arena.get_mut(root).is_expanded = true;

        mcts.revalidate_after_root_shift();

        let kept = mcts.arena.get(keep_node);
        assert!(kept.is_terminal);
        assert_eq!(kept.terminal_kind, TERMINAL_KIND_TWOFOLD);

        let reset = mcts.arena.get(reset_node);
        assert!(!reset.is_terminal);
        assert!(!reset.is_expanded);
        assert_eq!(reset.terminal_kind, TERMINAL_KIND_NONE);
        assert_eq!((reset.lower, reset.upper), (-1, 1));
    }

    #[test]
    fn test_value_err_weight_and_terminal_certainty() {
        let mut mcts = SingleMcts::new(Board::start());
        assert!((mcts.err_weight(0.0) - 1.0).abs() < 1e-6);
        assert!((mcts.err_weight(0.5) - 1.0).abs() < 1e-6);

        mcts.value_err_power = 1.0;
        let w_term = mcts.err_weight(0.0);
        let w_unc = mcts.err_weight(0.5);
        assert!((w_term - 20.0).abs() < 1e-4, "expected terminal weight 20.0, got {w_term}");
        assert!((w_unc - (1.0 / 0.55)).abs() < 1e-4, "expected 0.5 err weight ~1.818, got {w_unc}");
        assert!(w_term > w_unc);

        let cache = EvalCache::new(16);
        let h = compute_board_hash(&Board::start());
        cache.insert(h, CachedEval { priors: vec![1.0], q_priors: None, v: 0.1, d: 0.2, m_ply: 10.0, err: 0.25 });
        let hit = cache.get(h).expect("cache hit");
        assert!((hit.err - 0.25).abs() < 1e-6);
    }

    #[test]
    fn test_q_fpu_blending_and_unvisited_selection() {
        let b = Board::start();
        let legal = b.gen_legal();
        assert!(legal.len() >= 2);
        let side = b.side;
        let mut pol = vec![1e-4_f32; POLICY_SIZE_MCTS];
        let mut q_moves = vec![-0.9_f32; POLICY_SIZE_MCTS];
        let p0 = Board::move_to_idx(legal[0].0, legal[0].1, legal[0].2, side);
        let p1 = Board::move_to_idx(legal[1].0, legal[1].1, legal[1].2, side);
        pol[p0] = 0.6;
        pol[p1] = 0.3;
        q_moves[p0] = -0.9;
        q_moves[p1] = 0.9;

        let mut rng = 42u64;
        let mut mcts_off = SingleMcts::new(b.clone());
        mcts_off.add_dirichlet = false;
        mcts_off.q_fpu_weight = 0.0;
        mcts_off.expand_extract_priors(mcts_off.root, &b, &pol, Some(&q_moves), false, &mut rng);
        let c_off = mcts_off.arena.get(mcts_off.root).children[0];
        let m_off = mcts_off.arena.get(c_off).move_from_parent;
        let leaf_off = mcts_off.select().expect("leaf with q_fpu off");
        assert_eq!(mcts_off.arena.get(leaf_off).move_from_parent, m_off);

        let mut mcts_on = SingleMcts::new(b.clone());
        mcts_on.add_dirichlet = false;
        mcts_on.q_fpu_weight = 1.0;
        mcts_on.expand_extract_priors(mcts_on.root, &b, &pol, Some(&q_moves), false, &mut rng);
        let leaf_on = mcts_on.select().expect("leaf with q_fpu on");
        let chosen = mcts_on.arena.get(leaf_on).move_from_parent;
        let expected_m = (legal[1].0 << 10) | (legal[1].1 << 3) | legal[1].2.map(|pr| pr as u32 + 1).unwrap_or(0);
        assert_eq!(chosen, expected_m, "lower-prior unvisited child with q_prior=+0.9 must beat higher-prior q_prior=-0.9");

        // EvalCache hit preserves q_priors on re-expansion.
        let cache = EvalCache::new(64);
        let h = compute_board_hash(&b);
        let priors = vec![1.0 / legal.len() as f32; legal.len()];
        let mut q_priors = vec![-0.8_f32; legal.len()];
        q_priors[1] = 0.85;
        cache.insert(h, CachedEval { priors, q_priors: Some(q_priors.clone()), v: 0.0, d: 0.0, m_ply: 40.0, err: 0.5 });
        let mut mcts_c = SingleMcts::new(b.clone());
        mcts_c.add_dirichlet = false;
        mcts_c.q_fpu_weight = 1.0;
        let leaves = mcts_c.select_leaves_cached(1, Some(&cache));
        assert_eq!(leaves.len(), 1, "cache hit expands root, then attempt 2 selects best child");
        assert!(mcts_c.arena.get(mcts_c.root).is_expanded);
        let found = mcts_c.arena.get(mcts_c.root).children.iter()
            .find(|&&ci| mcts_c.arena.get(ci).move_from_parent == expected_m)
            .copied().expect("child present");
        assert!((mcts_c.arena.get(found).q_prior - 0.85).abs() < 1e-6);
        assert_eq!(mcts_c.pending[0], found, "attempt 2 must pick the q_prior=+0.85 child");
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
#[cfg(feature = "python")]
#[allow(unused_imports)]
mod mcts {
use super::*;

// RUST MCTS — tree lives in Rust, Python only feeds the neural network
// ═══════════════════════════════════════════════════════════════════════════════

pub(crate) const POLICY_SIZE_MCTS: usize = 7000;
pub(crate) const VIRTUAL_LOSS_V: i32 = 3;
// MCTS parameters from lc0 params.cc.
pub(crate) const C_PUCT_V: f32 = 1.745;
pub(crate) const FPU_REDUCTION_V: f32 = 0.330;        // how pessimistic an unvisited move is (lc0)
pub(crate) const C_PUCT_FACTOR: f32 = 3.894;   // CPuctFactor: log-growth multiplier
pub(crate) const C_PUCT_BASE: f32 = 38739.0;   // CPuctBase
// Dirichlet alpha computed dynamically: max(10/n_children, 0.1). See expand().
pub(crate) const DIRICHLET_EPS_V: f64 = 0.35; // raised from 0.25 — more exploration at start

// MLH normalization (must match CapablancaNet.MLH_PLY_NORM in Python).
// NN outputs [0,1] = "fraction of MLH_PLY_NORM half-moves". Multiplied in backup.
pub(crate) const MLH_PLY_NORM: f32 = 200.0;
// LC0 MEvaluator constants (params.cc:597-600). Effect activates only when |q| > THRESHOLD.
pub(crate) const M_SLOPE: f32 = 0.0027;
pub(crate) const M_CAP: f32 = 0.0345;
pub(crate) const M_THRESHOLD: f32 = 0.8;

// MctsNode without Board — like lc0: the board lives only in SingleMcts.root_board
// and is rebuilt in expand/collect_leaves by walking from the root (~90 bytes per
// node instead of ~300).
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
pub(crate) const TERMINAL_KIND_NONE: u8 = 0;     // not a terminal OR bounds-proven
pub(crate) const TERMINAL_KIND_NATURAL: u8 = 1;  // checkmate/stalemate/50-move/insufficient — permanent
pub(crate) const TERMINAL_KIND_TWOFOLD: u8 = 2;  // 2-fold inside tree — path-dependent

pub(crate) struct MctsNode {
    pub(crate) move_from_parent: u32,  // move used to reach this node
    pub(crate) prior: f32,             // selection prior, possibly mixed with root noise
    pub(crate) prior_raw: f32,         // normalized network prior, used for Gumbel targets
    pub(crate) q_prior: f32,           // optional per-move Q(s,a) prior from q_head (NAN = absent)
    pub(crate) visits: i32,
    pub(crate) wl: f32,               // running average Q (lc0: FinalizeScoreUpdate)
    pub(crate) d: f32,                // running average Draw probability (for contempt: Q = WL + draw_score*D)
    pub(crate) wsum: f32,             // sum of value_err weights for the weighted WL average
    pub(crate) m: f32,                // running average remaining plies (LC0 MLH). In PLY units (not normalized).
    pub(crate) virtual_loss: i32,
    pub(crate) children: Vec<usize>,
    pub(crate) is_expanded: bool,
    pub(crate) is_terminal: bool,
    pub(crate) terminal_kind: u8,     // see TERMINAL_KIND_*
    pub(crate) lower: i8,             // lower bound (proven worst-case) from POV of this node
    pub(crate) upper: i8,             // upper bound (proven best-case)
    pub(crate) side: u8,              // whose turn to move in this node (0=white, 1=black)
    pub(crate) parent: Option<usize>,
    // Position hash for O(1) repetition lookup. Set in expand().
    // 0 for unexpanded nodes — invalid for comparison.
    pub(crate) position_hash: u64,
}

impl MctsNode {
    pub(crate) fn new(move_from_parent: u32, prior: f32, side: u8, parent: Option<usize>) -> Self {
        MctsNode {
            move_from_parent, prior, prior_raw: prior, q_prior: f32::NAN, side,
            visits: 0, wl: 0.0, d: 0.0, wsum: 0.0, m: 0.0, virtual_loss: 0,
            children: Vec::new(),
            is_expanded: false, is_terminal: false,
            terminal_kind: TERMINAL_KIND_NONE,
            lower: -1, upper: 1,  // nothing proven
            parent,
            position_hash: 0,
        }
    }
    // wl is in this node's OWN POV and select() scores a child as `-child.q()`.
    // To make an in-flight node LESS attractive to the parent, each virtual visit
    // counts as a WIN (+1) here. Subtracting (old code) made parallel selects
    // collapse onto one leaf and under-fill the GPU batch.
    pub(crate) fn q(&self) -> f32 {
        if self.virtual_loss > 0 {
            let total = self.visits + self.virtual_loss;
            if total > 0 { (self.wl * self.visits as f32 + self.virtual_loss as f32) / total as f32 }
            else { 0.0 }
        } else {
            self.wl
        }
    }

    // Q_eff = wl + contempt * d, with the same virtual-loss correction as q().
    pub(crate) fn q_with_contempt(&self, contempt: f32) -> f32 {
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

pub(crate) struct Arena { nodes: Vec<MctsNode> }
impl Arena {
    pub(crate) fn new(cap: usize) -> Self { Arena { nodes: Vec::with_capacity(cap) } }
    pub(crate) fn add(&mut self, n: MctsNode) -> usize { let i = self.nodes.len(); self.nodes.push(n); i }
    pub(crate) fn get(&self, i: usize) -> &MctsNode { &self.nodes[i] }
    pub(crate) fn get_mut(&mut self, i: usize) -> &mut MctsNode { &mut self.nodes[i] }
}

pub(crate) fn xorshift64(s: &mut u64) -> f64 {
    *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17;
    (*s as f64) / (u64::MAX as f64)
}

// Marsaglia-Tsang needs alpha >= 1 (for alpha=0.3, sqrt(9*d) is NaN, and NaN priors
// made select() always pick children[0]); alpha < 1 uses Gamma(a) = Gamma(a+1) * U^(1/a).
pub(crate) fn sample_gamma(alpha: f64, rng: &mut u64) -> f64 {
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
        let g = sample_gamma(alpha + 1.0, rng);
        let u = xorshift64(rng).max(1e-15);
        g * u.powf(1.0 / alpha)
    }
}

pub(crate) fn dirichlet_noise(alpha: f64, n: usize, rng: &mut u64) -> Vec<f64> {
    let mut out: Vec<f64> = (0..n).map(|_| sample_gamma(alpha, rng)).collect();
    let sum: f64 = out.iter().sum();
    if sum > 0.0 { out.iter_mut().for_each(|x| *x /= sum); }
    out
}

pub(crate) struct SingleMcts {
    // Diagnostics of select() exit branches: [terminal, unexpanded, NO CHILDREN].
    // The third branch returns None without rolling anything back — if the search stalls,
    // that branch is to blame.
    pub(crate) dbg: [u64; 3],
    pub(crate) arena: Arena,
    pub(crate) root: usize,
    pub(crate) root_board: Board,
    pub(crate) pending: Vec<usize>,
    pub(crate) pending_boards: Vec<Board>,
    pub(crate) position_history: Vec<u64>,
    // root_history[0] = root_board, [1..] = moves BACKWARD from root (up to HISTORY_LEN-1 entries).
    // During leaf-walk we collect history by prepending new positions.
    pub(crate) root_history: Vec<Board>,
    // KLD early exit: previous root visits as (move_int, visits); None until the
    // first snapshot and after a root reset. Kept in Rust to avoid passing a
    // 7000-vector to Python on every check.
    pub(crate) kld_prev_snapshot: Option<Vec<(u32, i32)>>,
    // Root visits at the start of the current move (inherited via tree reuse), so
    // best_move_is_decided counts only sims done this move.
    pub(crate) move_start_visits: i32,
    // Contempt: select() uses Q_eff = wl + contempt * d (child POV). 0.0 = plain
    // MCTS, > 0 avoids draws, < 0 accepts them. Only used in select(), never in
    // backup/bounds, so statistics stay valid if it changes between moves.
    pub(crate) contempt: f32,
    // Base CPuct. The lc0 default (1.745) was tuned on 8x8 chess (~35 legal moves);
    // this board has ~45, hence a setter.
    pub(crate) c_puct: f32,
    pub(crate) fpu_reduction: f32,
    // KataGo Forced Playouts & Policy Target Pruning (0.0 = disabled, 2.0 = KataGo default).
    pub(crate) forced_playouts_k: f32,
    // Dirichlet noise on root priors: on for self-play, off for eval / FSF / lagged
    // play (deterministic measurement of the network's choice).
    pub(crate) add_dirichlet: bool,
    pub(crate) dirichlet_eps: f32,
    // Per-slot repetition planes in search (as in training's get_board_tensor).
    // Default false = slot-0-only. See ROADMAP / KNOWN_QUIRKS.
    pub(crate) rep_search_perslot: bool,
    // Uncertainty weighting: weight = 1/(0.05 + value_err)^power; 0 = off.
    pub(crate) value_err_power: f32,
    // Blend weight for per-move Q(s,a) prior into FPU on unvisited nodes (0 = off).
    pub(crate) q_fpu_weight: f32,
    // Python-side "game is done" (resigned / adjudicated / dropped), invisible to
    // is_over(). Without it collect_leaves kept spending batch slots on dead games.
    pub(crate) finished: bool,
    // is_over() is called on every step and runs gen_legal on the root; only
    // make_move changes the root and position_history, and it resets the cache.
    pub(crate) over_cache: Option<bool>,
}

/// The chosen leaf before encoding: history[0] is the leaf itself.
pub(crate) struct LeafEnc { history: Vec<Board>, rep: Vec<bool> }

// Pool games are independent, so leaf selection and applying the network outputs run
// per game in parallel. An own pool, not a global rayon one: the thread count must
// not depend on who else in the process uses rayon.
// Pool threads do not survive fork: a child process that inherited the parent's pool
// would hang forever. So the pool is tied to the pid and rebuilt in a child.
pub(crate) static POOL: std::sync::Mutex<Option<(u32, &'static rayon::ThreadPool)>> = std::sync::Mutex::new(None);
pub(crate) fn pool() -> &'static rayon::ThreadPool {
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



impl SingleMcts {
    pub(crate) fn board_hash(b: &Board) -> u64 { compute_board_hash(b) }

    #[cfg(test)]
    pub(crate) fn new(board: Board) -> Self {
        let h = Self::board_hash(&board);
        Self::new_with_history(board.clone(), vec![board], vec![h])
    }

    /// `position_history` is the real game history since the last irreversible
    /// move, root included (same invariant as `CapablancaEngine::position_history`).
    /// Without it a tree built mid-game cannot see repetitions of played positions.
    pub(crate) fn new_with_history(board: Board, root_history: Vec<Board>,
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
            forced_playouts_k: 0.0,
            add_dirichlet: true,
            dirichlet_eps: DIRICHLET_EPS_V as f32,
            rep_search_perslot: false,
            value_err_power: 0.0,
            q_fpu_weight: 0.0,
            finished: false,
            over_cache: None,
        }
    }

    /// Per-slot repetition flags matching training's `rep_flags()`: a history board
    /// is flagged if its position occurred >= 2 times in position_history plus the
    /// path root->leaf. Used only when rep_search_perslot is on.
    pub(crate) fn history_reps_at(&self, idx: usize, history: &[Board]) -> Vec<bool> {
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

    /// Stores (move_int, visits) of each root child for the KLD early exit.
    pub(crate) fn kld_take_snapshot(&mut self) {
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
    /// O(N_children) fast path when child order is unchanged, with linear fallback.
    pub(crate) fn kld_compute_gain(&self) -> f32 {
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
        for (idx_i, &(m, pv)) in prev.iter().enumerate() {
            if pv == 0 { continue; }
            let p = pv as f32 / pt;
            let cv = match root.children.get(idx_i) {
                Some(&ci) if self.arena.get(ci).move_from_parent == m => self.arena.get(ci).visits,
                _ => root.children.iter()
                    .map(|&ci| self.arena.get(ci))
                    .find(|c| c.move_from_parent == m)
                    .map_or(0, |c| c.visits),
            };
            let q = cv as f32 / ct;
            kl += p * ((p + eps).ln() - (q + eps).ln());
        }
        kl
    }

    /// Drops the KLD snapshot (RustMCTS::make_move calls it after a root shift).
    pub(crate) fn kld_reset(&mut self) {
        self.kld_prev_snapshot = None;
    }

    // Rebuilds the Board for node idx by replaying moves from the root.
    pub(crate) fn board_at(&self, idx: usize) -> Board {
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

    /// Board plus the last HISTORY_LEN positions for node idx (history planes).
    /// history[0] = leaf, history[1] = one move back, ..., then root_history[1..].
    pub(crate) fn board_with_history_at(&self, idx: usize) -> (Board, Vec<Board>) {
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

    pub(crate) fn fpu_at(&self, idx: usize) -> f32 {
        let parent = self.arena.get(idx);
        let mut visited_pol = 0.0f32;
        for &ci in &parent.children {
            let c = self.arena.get(ci);
            if c.visits > 0 || c.virtual_loss > 0 { visited_pol += c.prior; }
        }
        (parent.wl - self.fpu_reduction * visited_pol.sqrt()).max(-1.0)
    }

    pub(crate) fn select(&mut self) -> Option<usize> {
        let mut idx = self.root;
        loop {
            // Terminal: back up its known value (LC0-style) so parent Q converges to it.
            let (is_terminal, terminal_v, terminal_d, terminal_m) = {
                let n = self.arena.get(idx);
                (n.is_terminal, n.wl, n.d, n.m)
            };
            if is_terminal {
                self.dbg[0] += 1;
                self.backup_weighted(idx, terminal_v, terminal_d, terminal_m, self.err_weight(0.0));
                return None;
            }
            let is_exp = self.arena.get(idx).is_expanded;
            let no_kids = self.arena.get(idx).children.is_empty();
            if !is_exp { self.dbg[1] += 1; return Some(idx); }
            if no_kids { self.dbg[2] += 1; return None; }
            let parent_visits = (self.arena.get(idx).visits + self.arena.get(idx).virtual_loss).max(1);
            let sqrt_n = (parent_visits as f32).sqrt();

            // lc0 dynamic cpuct (params.cc): CPuct + CPuctFactor * ln((N + CPuctBase) / CPuctBase)
            // with 1.745 / 3.894 / 38739. N=0: 1.745, N=10K: ~2.6, N=100K: ~6.7.
            let cpuct = self.c_puct
                + C_PUCT_FACTOR * ((parent_visits as f32 + C_PUCT_BASE) / C_PUCT_BASE).ln();

            // FPU: value of an UNVISITED child = parent_q - reduction * sqrt(visited policy).
            // In lc0 (params.cc:568-572, 661-667) FpuStrategyAtRoot="same", so the root uses
            // the same reduction as every node; FpuValueAtRoot=1.0 is dead. This port used
            // to hardcode fpu=1.0 at the root: every unvisited root child outscored every
            // visited one, forcing a sweep of all ~42 root moves (2.3 visits/move at
            // 100 sims) and a uniform policy target. Fixed 2026-09-08,
            // see docs/experiments/policy_target_collapse.md.
            // FPU describes the position itself, not the parent's view of
            // in-flight children. q() includes virtual loss and would invent a
            // positive baseline for unvisited moves throughout a parallel batch.
            let parent_q = self.arena.get(idx).wl;
            let n_ch = self.arena.get(idx).children.len();
            let fpu = self.fpu_at(idx);

            let mut best = f32::NEG_INFINITY;
            let mut best_ci = self.arena.get(idx).children[0];
            // M-utility (LC0 MEvaluator, search.cc:111) is active only when |parent_q| > M_THRESHOLD.
            let parent_m = self.arena.get(idx).m;
            let m_active = parent_q.abs() > M_THRESHOLD;

            // Children are sorted by prior descending, and unvisited ones share one fpu, so
            // only the first unvisited child can win among them; the rest are skipped. VISITED
            // children can be anywhere in the order and may carry a bounds bias (+-100) or
            // M-utility despite a low prior, so all of them are scored (an early break here
            // once missed a proven-winning low-prior child).
            let mut seen_unvisited = false;
            for ci_pos in 0..n_ch {
                let ci = self.arena.get(idx).children[ci_pos];
                let c = self.arena.get(ci);
                let started = c.visits + c.virtual_loss;
                if self.q_fpu_weight == 0.0 && started == 0 && (c.lower, c.upper) == (-1, 1) {
                    // Later ordinary unvisited children have <= prior and the
                    // same FPU. Non-default bounds, however, must still be read.
                    if seen_unvisited { continue; }
                    seen_unvisited = true;
                }
                // child.q() is in the child's POV: negate for the parent.
                let q_val = if started > 0 {
                    -c.q_with_contempt(self.contempt)
                } else if self.q_fpu_weight > 0.0 && !c.q_prior.is_nan() {
                    ((1.0 - self.q_fpu_weight) * fpu + self.q_fpu_weight * c.q_prior).clamp(-1.0, 1.0)
                } else {
                    fpu
                };
                let mut score = q_val + cpuct * c.prior * sqrt_n / (1 + started) as f32;
                // Bounds-aware bias (LC0 StickyEndgames):
                //   c.upper == -1 → child guaranteed losing → parent wins: boost.
                //   c.lower == +1 → child guaranteed winning → parent loses: suppress.
                if c.upper == -1 { score += 100.0; }
                else if c.lower == 1 { score -= 100.0; }
                if idx == self.root && self.add_dirichlet && self.forced_playouts_k > 0.0
                    && started > 0 && c.lower != 1 && c.upper != -1
                {
                    let n_forced = (self.forced_playouts_k * c.prior * parent_visits as f32).sqrt();
                    if (started as f32) < n_forced {
                        score += 1000.0 + (n_forced - started as f32);
                    }
                }
                // M-utility: prefer short wins / long losses (visited children only).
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

    pub(crate) fn apply_vloss(&mut self, mut idx: usize, delta: i32) {
        loop {
            let n = self.arena.get_mut(idx);
            n.virtual_loss = if delta < 0 { (n.virtual_loss + delta).max(0) } else { n.virtual_loss + delta };
            match n.parent { Some(p) => idx = p, None => break }
        }
    }

    /// How many times the leaf position occurred in total: in position_history
    /// (root included) plus on the path root (excl.) -> leaf (incl., if leaf != root),
    /// using position_hash stored in nodes by expand().
    pub(crate) fn rep_count_at_leaf(&self, leaf_idx: usize, leaf_board: &Board) -> u32 {
        self.rep_count_at_leaf_hash(leaf_idx, compute_board_hash(leaf_board))
    }

    pub(crate) fn rep_count_at_leaf_hash(&self, leaf_idx: usize, leaf_hash: u64) -> u32 {
        let history_count = self.position_history.iter()
            .filter(|&&h| h == leaf_hash).count() as u32;

        // The leaf counts itself unless it is the root (already in position_history);
        // without that check the first root expand got total 2 and became a terminal.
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

    /// Repetition draw for the search (LC0 heuristic). Two-fold counts only if the
    /// earlier occurrence is inside the tree (root or below), as in lc0
    /// (depth >= PliesSincePrevRepetition); a repeat of a position from before the
    /// root needs a real third occurrence. The root itself is exempt: otherwise a
    /// root that already repeated once would expand as a childless terminal
    /// (a real 3-fold root is handled by `is_over()`).
    pub(crate) fn is_repetition_at_leaf(&self, leaf_idx: usize, leaf_board: &Board) -> bool {
        self.is_repetition_at_leaf_hash(leaf_idx, compute_board_hash(leaf_board))
    }

    pub(crate) fn is_repetition_at_leaf_hash(&self, leaf_idx: usize, h: u64) -> bool {
        if leaf_idx == self.root { return false; }
        let mut cur = leaf_idx;
        while let Some(p) = self.arena.get(cur).parent {
            let pn = self.arena.get(p);
            if pn.position_hash != 0 && pn.position_hash == h { return true; }
            if p == self.root { break; }
            cur = p;
        }
        // No tree ancestor matched `h`, so path_count is 1 (the leaf itself).
        self.position_history.iter().filter(|&&x| x == h).count() >= 2
    }

    pub(crate) fn expand(&mut self, idx: usize, board: &Board, policy: &[f32], add_noise: bool, rng: &mut u64) {
        let _ = self.expand_extract_priors(idx, board, policy, None, add_noise, rng);
    }

    pub(crate) fn expand_with_legal_priors(
        &mut self,
        idx: usize,
        board: &Board,
        legal: &[(u32, u32, Option<usize>)],
        raw_priors: &[f32],
        raw_q_priors: Option<&[f32]>,
        add_noise: bool,
        rng: &mut u64,
    ) {
        let board_hash = compute_board_hash(board);
        self.arena.get_mut(idx).position_hash = board_hash;
        let natural_terminal = legal.is_empty()
            || board.halfmove_clock >= 100
            || board.is_insufficient_material();
        let twofold_terminal = !natural_terminal && self.is_repetition_at_leaf(idx, board);
        if natural_terminal || twofold_terminal {
            let side = board.side;
            let v: i8 = if legal.is_empty() {
                if board.in_check(side) { -1 } else { 0 }
            } else { 0 };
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
        let mut priors = raw_priors.to_vec();
        let dirichlet_eps = self.dirichlet_eps;
        if add_noise {
            let dynamic_alpha = (10.0_f64 / n as f64).max(0.1);
            let noise = dirichlet_noise(dynamic_alpha, n, rng);
            for (p, &nd) in priors.iter_mut().zip(noise.iter()) {
                *p = (1.0 - dirichlet_eps) * *p + dirichlet_eps * nd as f32;
            }
        }
        let parent_side = board.side;
        let child_side = (1 - parent_side) as u8;
        let mut child_ids = Vec::with_capacity(n);
        let has_q = raw_q_priors.map_or(false, |qp| qp.len() == n);
        for (i, &(f, t, p)) in legal.iter().enumerate() {
            let m = (f << 10) | (t << 3) | p.map(|pr| pr as u32 + 1).unwrap_or(0);
            let ci = self.arena.add(MctsNode::new(m, priors[i], child_side, Some(idx)));
            let node = self.arena.get_mut(ci);
            node.prior_raw = raw_priors[i];
            if has_q {
                let qv = raw_q_priors.unwrap()[i];
                if qv.is_finite() {
                    node.q_prior = qv.clamp(-1.0, 1.0);
                }
            }
            child_ids.push(ci);
        }
        let mut pairs: Vec<(usize, f32)> = child_ids.iter()
            .map(|&ci| (ci, self.arena.get(ci).prior))
            .collect();
        pairs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        self.arena.get_mut(idx).children = pairs.into_iter().map(|(ci, _)| ci).collect();
        self.arena.get_mut(idx).is_expanded = true;
    }

    pub(crate) fn expand_extract_priors(
        &mut self,
        idx: usize,
        board: &Board,
        policy: &[f32],
        q_moves: Option<&[f32]>,
        add_noise: bool,
        rng: &mut u64,
    ) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let board_hash = compute_board_hash(board);
        self.arena.get_mut(idx).position_hash = board_hash;
        let legal = board.gen_legal();
        let natural_terminal = legal.is_empty()
            || board.halfmove_clock >= 100
            || board.is_insufficient_material();
        let twofold_terminal = !natural_terminal && self.is_repetition_at_leaf(idx, board);
        if natural_terminal || twofold_terminal {
            self.expand_with_legal_priors(idx, board, &legal, &[], None, add_noise, rng);
            return None;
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
        let q_priors = q_moves.map(|qm| {
            legal.iter().map(|&(f, t, p)| {
                let pi = Board::move_to_idx(f, t, p, side);
                if pi < qm.len() && qm[pi].is_finite() { qm[pi].clamp(-1.0, 1.0) } else { f32::NAN }
            }).collect::<Vec<f32>>()
        });
        self.expand_with_legal_priors(idx, board, &legal, &priors, q_priors.as_deref(), add_noise, rng);
        Some((priors, q_priors))
    }

    #[inline]
    pub(crate) fn err_weight(&self, err: f32) -> f32 {
        if self.value_err_power > 0.0 {
            (0.05_f32 + err.clamp(0.0, 1.0)).powf(-self.value_err_power)
        } else {
            1.0
        }
    }

    pub(crate) fn backup(&mut self, idx: usize, value: f32, draw_prob: f32, mlh_ply: f32) {
        self.backup_weighted(idx, value, draw_prob, mlh_ply, 1.0);
    }

    pub(crate) fn backup_weighted(&mut self, mut idx: usize, value: f32, draw_prob: f32,
                                  mlh_ply: f32, weight: f32) {
        // Running averages (LC0 FinalizeScoreUpdate); wl flips sign per level (negamax),
        // d does not, m grows by one ply per level going up from the leaf.
        // virtual_loss is NOT touched here: the caller pairs apply_vloss(+V) at select
        // time with apply_vloss(-V) in apply_inference_flat. Removing it here too
        // double-removed other in-flight leaves' vloss on shared ancestors (and the
        // terminal path in select() has no +V at all), collapsing parallel selects.
        let w = weight.max(1e-4);
        let mut sign = 1.0f32;
        let mut plies_from_leaf = 0.0f32;
        loop {
            let n = self.arena.get_mut(idx);
            n.visits += 1;
            n.wsum += w;
            n.wl += (value * sign - n.wl) * (w / n.wsum);
            n.d  += (draw_prob - n.d) / n.visits as f32;
            n.m  += (mlh_ply + plies_from_leaf - n.m) / n.visits as f32;
            sign *= -1.0;
            plies_from_leaf += 1.0;
            match n.parent { Some(p) => idx = p, None => break }
        }
    }

    /// Bounds propagation upward from a newly proven node (LC0 StickyEndgames):
    /// parent.lower = max(-child.upper), parent.upper = max(-child.lower); if they
    /// meet, the parent becomes terminal and propagation continues.
    pub(crate) fn propagate_bounds_from(&mut self, from_idx: usize) {
        let mut cur = from_idx;
        while let Some(parent) = self.arena.get(cur).parent {
            if !self.maybe_set_bounds(parent) { break; }
            cur = parent;
        }
    }

    pub(crate) fn maybe_set_bounds(&mut self, parent: usize) -> bool {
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

            // LC0 AdjustForTerminal (node.cc:368): ancestors averaged this node's stale
            // old_wl over p_visits visits; correct them:
            // ancestor.wl += sign * p_visits * (new_wl - old_wl) / ancestor.visits
            // (sign alternates, d does not flip).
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

    // Early stop: the best root move cannot be caught by the second best within the
    // remaining sims. Uses sims_done_this_move (never inherited tree-reuse visits)
    // and respects min_sims_for_decided (< 0 disables early stop).
    pub(crate) fn best_move_is_decided(
        &self,
        sims_remaining: i32,
        sims_done_this_move: i32,
        min_sims_for_decided: i32,
    ) -> bool {
        if min_sims_for_decided < 0 { return false; }
        let root = self.arena.get(self.root);
        if !root.is_expanded || root.children.len() < 2 { return false; }
        if sims_done_this_move < min_sims_for_decided.max(10) { return false; }
        let mut best = 0i32;
        let mut second = 0i32;
        for &ci in &root.children {
            let v = self.arena.get(ci).visits;
            if v > best { second = best; best = v; }
            else if v > second { second = v; }
        }
        second + sims_remaining < best
    }

    pub(crate) fn can_search(&mut self, target_sims_per_game: i32, min_sims_for_decided: i32) -> bool {
        if self.finished || self.is_over() || self.arena.get(self.root).is_terminal {
            return false;
        }
        if target_sims_per_game > 0 && min_sims_for_decided >= 0 {
            let visits_so_far = self.arena.get(self.root).visits;
            let sims_done_this_move = (visits_so_far - self.move_start_visits).max(0);
            let sims_remaining = (target_sims_per_game - sims_done_this_move).max(0);
            if self.best_move_is_decided(sims_remaining, sims_done_this_move, min_sims_for_decided) {
                return false;
            }
        }
        true
    }

    pub(crate) fn board_at_leaf(&self, idx: usize) -> Board {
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
        let mut board = self.root_board.clone();
        for &m in path.iter().rev() {
            let f = (m >> 10) & 0x7F;
            let t = (m >> 3) & 0x7F;
            let pv = m & 0b111;
            let p = if pv == 0 { None } else { Some((pv - 1) as usize) };
            board.apply_move(f, t, p);
        }
        board
    }

    // Leaf selection without encoding: encoding runs as a separate parallel
    // pass straight into the shared batch buffer.
    #[allow(dead_code)]
    pub(crate) fn select_leaves(&mut self, parallel: usize) -> Vec<LeafEnc> {
        self.select_leaves_cached(parallel, None)
    }

    pub(crate) fn select_leaves_cached(&mut self, parallel: usize, eval_cache: Option<&EvalCache>) -> Vec<LeafEnc> {
        self.pending.clear();
        self.pending_boards.clear();
        if self.arena.get(self.root).is_terminal {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(parallel);
        let max_attempts = if eval_cache.is_some() { parallel * 3 } else { parallel };
        for _ in 0..max_attempts {
            if out.len() >= parallel { break; }
            if let Some(leaf) = self.select() {
                if self.arena.get(leaf).is_terminal { continue; }
                if self.pending.contains(&leaf) { continue; }
                if let Some(cache) = eval_cache {
                    if !(leaf == self.root && self.add_dirichlet) {
                        let leaf_board = self.board_at_leaf(leaf);
                        let h = compute_board_hash(&leaf_board);
                        if let Some(cached) = cache.get(h) {
                            let legal = leaf_board.gen_legal();
                            if legal.len() == cached.priors.len() {
                                let mut dummy_rng = 0u64;
                                self.expand_with_legal_priors(leaf, &leaf_board, &legal, &cached.priors, cached.q_priors.as_deref(), false, &mut dummy_rng);
                                let leaf_terminal = self.arena.get(leaf).is_terminal;
                                let (v, d, m_ply) = if leaf_terminal {
                                    let n = self.arena.get(leaf);
                                    (n.wl, n.d, 0.0_f32)
                                } else {
                                    (cached.v, cached.d, cached.m_ply)
                                };
                                let w = if leaf_terminal {
                                    self.err_weight(0.0)
                                } else {
                                    self.err_weight(cached.err)
                                };
                                self.backup_weighted(leaf, v, d, m_ply, w);
                                if leaf_terminal {
                                    self.propagate_bounds_from(leaf);
                                }
                                continue;
                            }
                        }
                    }
                }
                self.apply_vloss(leaf, VIRTUAL_LOSS_V);
                let (leaf_board, history) = self.board_with_history_at(leaf);
                let rep_flags = if self.rep_search_perslot {
                    self.history_reps_at(leaf, &history)
                } else {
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

    #[allow(dead_code)]
    pub(crate) fn apply_inference_flat(&mut self, pol_flat: &[f32], policy_size: usize,
                            values: &[f32], draws: &[f32], mlhs: &[f32], rng: &mut u64) {
        self.apply_inference_flat_cached(pol_flat, policy_size, values, draws, mlhs, &[], None, rng, None);
    }

    pub(crate) fn apply_inference_flat_cached(&mut self, pol_flat: &[f32], policy_size: usize,
                            values: &[f32], draws: &[f32], mlhs: &[f32], value_errs: &[f32],
                            q_moves_flat: Option<&[f32]>, rng: &mut u64, eval_cache: Option<&EvalCache>) {
        debug_assert_eq!(self.pending.len(), values.len());
        if self.pending.len() != values.len() {
            eprintln!("apply_inference_flat: pending/value length mismatch — draining virtual loss");
            for leaf in std::mem::take(&mut self.pending) {
                self.apply_vloss(leaf, -VIRTUAL_LOSS_V);
            }
            self.pending_boards.clear();
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        let boards  = std::mem::take(&mut self.pending_boards);
        for (i, leaf) in pending.into_iter().enumerate() {
            self.apply_vloss(leaf, -VIRTUAL_LOSS_V);
            let is_root = leaf == self.root && self.add_dirichlet;
            let was_unexpanded = !self.arena.get(leaf).is_expanded;
            let mut extracted: Option<(Vec<f32>, Option<Vec<f32>>)> = None;
            if was_unexpanded {
                let start = i * policy_size;
                let end = start + policy_size;
                if end <= pol_flat.len() {
                    let qm_slice = q_moves_flat.and_then(|qm| {
                        if end <= qm.len() { Some(&qm[start..end]) } else { None }
                    });
                    if let Some(board) = boards.get(i) {
                        extracted = self.expand_extract_priors(leaf, board, &pol_flat[start..end], qm_slice, is_root, rng);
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
            let leaf_err = value_errs.get(i).copied().unwrap_or(0.5).clamp(0.0, 1.0);
            if !leaf_terminal {
                if let (Some(cache), Some((priors, q_priors)), Some(board)) = (eval_cache, extracted, boards.get(i)) {
                    cache.insert(compute_board_hash(board), CachedEval { priors, q_priors, v, d, m_ply, err: leaf_err });
                }
            }
            let err_w = if leaf_terminal { self.err_weight(0.0) } else { self.err_weight(leaf_err) };
            self.backup_weighted(leaf, v, d, m_ply, err_w);
            if was_unexpanded && leaf_terminal {
                self.propagate_bounds_from(leaf);
            }
        }
    }

    /// Best root move by the lc0 rule (search.cc:727 GetBestChildrenNoTemperature):
    /// FIRST the outcome class, and only inside the class the visits. A proven mate
    /// gets three visits and by visits alone loses to a move that was
    /// spun two hundred times — that is how 9 proven wins out of 12 were lost.
    /// Among wins the shortest by m is taken, among losses the longest.
    /// Returns the policy index or -1.
    pub(crate) fn best_move_idx(&self) -> i32 {
        let root = self.arena.get(self.root);
        if root.children.is_empty() { return -1; }
        // 2 = proven win, 1 = unknown, 0 = proven loss
        let rank = |c: &MctsNode| -> u8 {
            if c.upper == -1 { 2 } else if c.lower == 1 { 0 } else { 1 }
        };
        // If nothing is proven — return -1 and do not interfere: otherwise the substitution
        // would overwrite the temperature sampling in the opening.
        // A proven loss of one of the moves is not a reason either: we interfere only
        // if there is a proven win or everything is lost.
        let rs: Vec<u8> = root.children.iter().map(|&ci| rank(self.arena.get(ci))).collect();
        if !rs.contains(&2) && !rs.iter().all(|&r| r == 0) { return -1; }
        let mut best: Option<usize> = None;
        for &ci in &root.children {
            let b = match best { Some(b) => b, None => { best = Some(ci); continue } };
            let (c, o) = (self.arena.get(ci), self.arena.get(b));
            let (rc, ro) = (rank(c), rank(o));
            let better = if rc != ro { rc > ro }
                else if rc == 2 { c.m < o.m }              // shortest win
                else if rc == 0 { c.m > o.m }              // longest loss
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

    pub(crate) fn root_policy_visits(&self) -> Vec<(usize, i32)> {
        let root = self.arena.get(self.root);
        if root.children.is_empty() {
            return Vec::new();
        }
        if !(self.add_dirichlet && self.forced_playouts_k > 0.0) {
            return root.children.iter()
                .map(|&ci| (ci, self.arena.get(ci).visits))
                .filter(|&(_, v)| v > 0)
                .collect();
        }
        let mut best_ci = root.children[0];
        for &ci in &root.children {
            let c = self.arena.get(ci);
            let b = self.arena.get(best_ci);
            if c.visits > b.visits || (c.visits == b.visits && -c.q() > -b.q()) {
                best_ci = ci;
            }
        }
        let parent_visits = root.visits.max(1);
        let sqrt_n = (parent_visits as f32).sqrt();
        let cpuct = self.c_puct
            + C_PUCT_FACTOR * ((parent_visits as f32 + C_PUCT_BASE) / C_PUCT_BASE).ln();
        let best_c = self.arena.get(best_ci);
        let puct_best = -best_c.q() + cpuct * best_c.prior * sqrt_n / (1 + best_c.visits) as f32;

        let mut out = Vec::with_capacity(root.children.len());
        for &ci in &root.children {
            let c = self.arena.get(ci);
            if c.visits <= 0 { continue; }
            if ci == best_ci {
                out.push((ci, c.visits));
                continue;
            }
            if c.visits <= 1 { continue; }
            let n_forced = (self.forced_playouts_k * c.prior * parent_visits as f32).sqrt().floor() as i32;
            let cq = -c.q();
            let v_kept = if puct_best > cq + 1e-6 {
                let denom = (cpuct * c.prior * sqrt_n) / (puct_best - cq);
                let v_min = (denom - 1.0).ceil() as i32;
                v_min.max(c.visits - n_forced).clamp(0, c.visits)
            } else {
                c.visits
            };
            if v_kept > 1 {
                out.push((ci, v_kept));
            }
        }
        out
    }

    pub(crate) fn get_policy_sparse(&self) -> (Vec<i32>, Vec<f32>) {
        let pv = self.root_policy_visits();
        let total: i32 = pv.iter().map(|&(_, v)| v).sum();
        let mut idxs = Vec::with_capacity(pv.len());
        let mut vals = Vec::with_capacity(pv.len());
        if total > 0 {
            let side = self.root_board.side;
            for (ci, visits) in pv {
                let c = self.arena.get(ci);
                let m = c.move_from_parent;
                let f = (m >> 10) & 0x7F;
                let t = (m >> 3) & 0x7F;
                let p_bits = m & 0b111;
                let p = if p_bits == 0 { None } else { Some((p_bits - 1) as usize) };
                // Canonical index (see Board::move_to_idx).
                let idx = Board::move_to_idx(f, t, p, side);
                if idx < POLICY_SIZE_MCTS {
                    idxs.push(idx as i32);
                    vals.push(visits as f32 / total as f32);
                }
            }
        }
        (idxs, vals)
    }

    /// Returns (policy_idxs, priors, visits, q_parent), q_parent = -child.q() =
    /// value of the move from the side to move's POV. Unvisited children have
    /// q_parent=0 and visits=0; the caller completes them with v_mix.
    pub(crate) fn get_root_children_stats(&self) -> (Vec<i32>, Vec<f32>, Vec<i32>, Vec<f32>) {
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
                priors.push(c.prior_raw);
                visits.push(c.visits);
                // -child.q(): value of the move in the parent's POV
                qs.push(-c.q());
            }
        }
        (idxs, priors, visits, qs)
    }

    pub(crate) fn get_policy(&self) -> Vec<f32> {
        let pv = self.root_policy_visits();
        let total: i32 = pv.iter().map(|&(_, v)| v).sum();
        let mut pol = vec![0.0f32; POLICY_SIZE_MCTS];
        if total > 0 {
            let side = self.root_board.side;
            for (ci, visits) in pv {
                let c = self.arena.get(ci);
                let m = c.move_from_parent;
                let f = (m >> 10) & 0x7F;
                let t = (m >> 3) & 0x7F;
                let p_bits = m & 0b111;
                let p = if p_bits == 0 { None } else { Some((p_bits - 1) as usize) };
                // Canonical index (see Board::move_to_idx).
                let idx = Board::move_to_idx(f, t, p, side);
                if idx < POLICY_SIZE_MCTS { pol[idx] = visits as f32 / total as f32; }
            }
        }
        pol
    }

    pub(crate) fn is_over(&mut self) -> bool {
        if let Some(v) = self.over_cache { return v; }
        let v = self.is_over_uncached();
        self.over_cache = Some(v);
        v
    }

    pub(crate) fn is_over_uncached(&self) -> bool {
        if self.root_board.halfmove_clock >= 100 { return true; }
        if self.root_board.is_insufficient_material() { return true; }
        // Three-fold repetition: current position already in history (pushed in make_move),
        // 3-fold = this position occurred >= 3 times.
        let cur_hash = Self::board_hash(&self.root_board);
        let repeats = self.position_history.iter().filter(|&&h| h == cur_hash).count();
        if repeats >= 3 { return true; }
        self.root_board.gen_legal().is_empty()
    }

    pub(crate) fn root_value(&self) -> f32 {
        self.arena.get(self.root).wl
    }

    pub(crate) fn root_draw(&self) -> f32 {
        self.arena.get(self.root).d
    }

    // Recursively copies a subtree from self.arena into new_arena (without Board).
    pub(crate) fn copy_subtree(&self, old_idx: usize, new_arena: &mut Arena, new_parent: Option<usize>) -> usize {
        let old_node = self.arena.get(old_idx);
        let mut new_node = MctsNode::new(
            old_node.move_from_parent,
            old_node.prior,
            old_node.side,
            new_parent,
        );
        new_node.prior_raw     = old_node.prior_raw;
        new_node.q_prior       = old_node.q_prior;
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

    pub(crate) fn make_move(&mut self, m_int: u32) {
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

        // Tree GC: copy only the kept subtree into a new arena.
        let mut new_arena = Arena::new(8192);
        self.root = if let Some(ci) = child_idx {
            self.copy_subtree(ci, &mut new_arena, None)
        } else {
            // Move was not in the tree — create root from scratch
            new_arena.add(MctsNode::new(m_int, 1.0, new_side, None))
        };
        self.arena = new_arena;
        self.move_start_visits = self.arena.get(self.root).visits;
        self.pending.clear();
        self.pending_boards.clear();
        // An irreversible move (halfmove_clock == 0) makes older positions unrepeatable.
        let new_hash = Self::board_hash(&self.root_board);
        self.arena.get_mut(self.root).position_hash = new_hash;
        if self.root_board.halfmove_clock == 0 {
            self.position_history.clear();
        }
        self.position_history.push(new_hash);
        // History planes: newest position first.
        self.root_history.insert(0, self.root_board.clone());
        if self.root_history.len() > HISTORY_LEN {
            self.root_history.truncate(HISTORY_LEN);
        }
        // LC0 EnsureNodeTwoFoldCorrectForDepth (search.cc:1532).
        self.revalidate_after_root_shift();
    }

    /// Revalidate terminals after a root shift (LC0 EnsureNodeTwoFoldCorrect):
    /// natural ones stay; 2-fold ones are re-checked against the new path and, if
    /// no longer a repetition, reset to an unexpanded leaf; bounds-proven ones
    /// (kind NONE + is_terminal) get their bounds reset and are rediscovered.
    pub(crate) fn revalidate_after_root_shift(&mut self) {
        let n_nodes = self.arena.nodes.len();
        for idx in 0..n_nodes {
            let (term, kind) = {
                let n = self.arena.get(idx);
                (n.is_terminal, n.terminal_kind)
            };
            if !term { continue; }
            if kind == TERMINAL_KIND_NATURAL { continue; }
            if kind == TERMINAL_KIND_TWOFOLD {
                let stored_hash = self.arena.get(idx).position_hash;
                let h = if stored_hash != 0 {
                    stored_hash
                } else {
                    compute_board_hash(&self.board_at(idx))
                };
                if self.is_repetition_at_leaf_hash(idx, h) {
                    continue;  // still a repetition
                }
                // No longer a repetition: back to an unexpanded leaf.
                let n = self.arena.get_mut(idx);
                n.is_terminal = false;
                n.is_expanded = false;
                n.terminal_kind = TERMINAL_KIND_NONE;
                n.lower = -1;
                n.upper = 1;
                n.children.clear();
                // wl/d/visits preserved — will be refined by new simulations.
            } else {
                // Bounds-proven terminal: keep children, reset flag and bounds.
                let n = self.arena.get_mut(idx);
                n.is_terminal = false;
                n.lower = -1;
                n.upper = 1;
            }
        }
        // The loop above only erases bounds; re-derive them from the surviving terminals
        // so proven mates are not forgotten on every root shift.
        for idx in 0..n_nodes {
            let n = self.arena.get(idx);
            if n.is_terminal && n.terminal_kind != TERMINAL_KIND_NONE {
                self.propagate_bounds_from(idx);
            }
        }
    }

    /// Re-applies Dirichlet noise to the root children's priors after a root shift;
    /// otherwise noise would only apply on the first move of the game.
    pub(crate) fn renoise_root(&mut self, rng: &mut u64) {
        let root_idx = self.root;
        let children: Vec<usize> = self.arena.get(root_idx).children.clone();
        let n = children.len();
        if n == 0 { return; }
        let dynamic_alpha = (10.0_f64 / n as f64).max(0.1);
        let noise = dirichlet_noise(dynamic_alpha, n, rng);
        let dirichlet_eps = self.dirichlet_eps;
        for (i, ci) in children.iter().enumerate() {
            // Always mix the immutable network prior. Feeding the previous noisy
            // mixture back in would accumulate noise and corrupt re-noising.
            let p = self.arena.get(*ci).prior_raw;
            let mixed = (1.0 - dirichlet_eps) * p
                      + dirichlet_eps * noise[i] as f32;
            self.arena.get_mut(*ci).prior = mixed;
        }
        // Re-sort by the new priors: select() relies on the order.
        let mut pairs: Vec<(usize, f32)> = children.iter()
            .map(|&ci| (ci, self.arena.get(ci).prior))
            .collect();
        pairs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        self.arena.get_mut(root_idx).children = pairs.into_iter().map(|(ci, _)| ci).collect();
    }
}

#[derive(Clone)]
pub(crate) struct CachedEval {
    pub(crate) priors: Vec<f32>,
    pub(crate) q_priors: Option<Vec<f32>>,
    pub(crate) v: f32,
    pub(crate) d: f32,
    pub(crate) m_ply: f32,
    pub(crate) err: f32,
}

const EVAL_CACHE_SHARDS: usize = 64;

pub(crate) struct EvalCache {
    shards: Vec<std::sync::Mutex<std::collections::HashMap<u64, CachedEval>>>,
    shard_cap: std::sync::atomic::AtomicUsize,
    hits: std::sync::atomic::AtomicU64,
    misses: std::sync::atomic::AtomicU64,
}

impl EvalCache {
    pub(crate) fn new(max_entries: usize) -> Self {
        let mut shards = Vec::with_capacity(EVAL_CACHE_SHARDS);
        for _ in 0..EVAL_CACHE_SHARDS {
            shards.push(std::sync::Mutex::new(std::collections::HashMap::new()));
        }
        let shard_cap = if max_entries == 0 { 0 } else { (max_entries / EVAL_CACHE_SHARDS).max(1) };
        EvalCache {
            shards,
            shard_cap: std::sync::atomic::AtomicUsize::new(shard_cap),
            hits: std::sync::atomic::AtomicU64::new(0),
            misses: std::sync::atomic::AtomicU64::new(0),
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.shard_cap.load(std::sync::atomic::Ordering::Relaxed) > 0
    }

    pub(crate) fn set_max_entries(&self, max_entries: usize) {
        let cap = if max_entries == 0 { 0 } else { (max_entries / EVAL_CACHE_SHARDS).max(1) };
        self.shard_cap.store(cap, std::sync::atomic::Ordering::Relaxed);
        if cap == 0 {
            self.clear();
        }
    }

    pub(crate) fn clear(&self) {
        for s in &self.shards {
            if let Ok(mut g) = s.lock() { g.clear(); }
        }
        self.hits.store(0, std::sync::atomic::Ordering::Relaxed);
        self.misses.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn get(&self, hash: u64) -> Option<CachedEval> {
        if !self.is_enabled() { return None; }
        let idx = (hash as usize) & (EVAL_CACHE_SHARDS - 1);
        let guard = self.shards[idx].lock().ok()?;
        if let Some(entry) = guard.get(&hash) {
            self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(entry.clone())
        } else {
            self.misses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            None
        }
    }

    pub(crate) fn insert(&self, hash: u64, val: CachedEval) {
        let cap = self.shard_cap.load(std::sync::atomic::Ordering::Relaxed);
        if cap == 0 { return; }
        let idx = (hash as usize) & (EVAL_CACHE_SHARDS - 1);
        if let Ok(mut guard) = self.shards[idx].lock() {
            if guard.len() >= cap && !guard.contains_key(&hash) {
                if let Some(&k) = guard.keys().next() {
                    guard.remove(&k);
                }
            }
            guard.insert(hash, val);
        }
    }

    pub(crate) fn stats(&self) -> (u64, u64) {
        (
            self.hits.load(std::sync::atomic::Ordering::Relaxed),
            self.misses.load(std::sync::atomic::Ordering::Relaxed),
        )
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
    eval_cache: EvalCache,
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
        // Default seed is the system time, so RustMCTS instances created per game
        // (fsf/lagged) don't share Dirichlet noise; an explicit seed makes runs
        // reproducible (needed for self-play A/B).
        let seed = seed.unwrap_or_else(|| std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0xdeadbeefcafe1234u64))
            .wrapping_mul(0x9e3779b97f4a7c15)
            .wrapping_add(0xbf58476d1ce4e5b9);
        RustMCTS { games, parallel_sims, rng: seed, leaf_counts: Vec::new(), eval_cache: EvalCache::new(0) }
    }

    /// Set KataGo Forced Playouts coefficient k (0.0 = off, 2.0 = KataGo default).
    pub fn set_forced_playouts_k(&mut self, k: f32) {
        for g in self.games.iter_mut() { g.forced_playouts_k = k.max(0.0); }
    }

    /// Set max entries for the in-Rust Zobrist NN eval cache (0 = disabled).
    pub fn set_eval_cache_size(&mut self, max_entries: usize) {
        self.eval_cache.set_max_entries(max_entries);
    }

    /// Clear the in-Rust NN eval cache (call when weights are updated).
    pub fn clear_eval_cache(&mut self) {
        self.eval_cache.clear();
    }

    /// Return (hits, misses) of the in-Rust NN eval cache.
    pub fn get_eval_cache_stats(&self) -> (u64, u64) {
        self.eval_cache.stats()
    }

    /// Set the contempt factor on every per-game MCTS. 0.0 = standard play.
    /// Positive values make the search avoid draws; negative values welcome them.
    /// Takes effect on the next selection — accumulated wl/d stay valid.
    pub fn set_value_err_weight_power(&mut self, power: f32) {
        let p = if power.is_finite() && power > 0.0 { power } else { 0.0 };
        for g in self.games.iter_mut() { g.value_err_power = p; }
    }

    pub fn set_q_fpu_weight(&mut self, weight: f32) {
        let w = if weight.is_finite() { weight.clamp(0.0, 1.0) } else { 0.0 };
        for g in self.games.iter_mut() { g.q_fpu_weight = w; }
    }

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

    /// Toggle root Dirichlet noise (default true; false = deterministic eval/FSF/lagged).
    /// Noise already applied is not retracted.
    pub fn set_add_dirichlet(&mut self, enabled: bool) {
        for g in self.games.iter_mut() { g.add_dirichlet = enabled; }
    }

    /// Root Dirichlet mixture weight (0 = pure network priors, 1 = pure noise).
    pub fn set_dirichlet_eps(&mut self, eps: f32) {
        assert!(eps.is_finite() && (0.0..=1.0).contains(&eps),
                "dirichlet_eps must be finite and in [0, 1]");
        for g in self.games.iter_mut() { g.dirichlet_eps = eps; }
    }

    /// Per-slot repetition planes in search (default false = slot-0-only).
    pub fn set_rep_search_perslot(&mut self, enabled: bool) {
        for g in self.games.iter_mut() { g.rep_search_perslot = enabled; }
    }

    /// Mark a game as done (resigned / adjudicated / length cap) so `collect_leaves`
    /// skips it. Idempotent; out-of-range indices are ignored; pending vloss is drained.
    pub fn set_game_finished(&mut self, game_idx: usize) {
        if game_idx < self.games.len() && !self.games[game_idx].finished {
            self.games[game_idx].finished = true;
            self.drain_pending_vloss(game_idx, game_idx + 1);
        }
    }

    /// Restart one slot on a different game, keeping every other slot's tree
    /// (rebuilding the whole `RustMCTS` would destroy their tree reuse).
    /// Contempt, c_puct, FPU, Dirichlet and repetition-encoding settings are
    /// carried over from the slot's previous occupant.
    pub fn reset_game(&mut self, game_idx: usize, engine: PyRef<CapablancaEngine>) {
        if game_idx >= self.games.len() { return; }
        let old = &self.games[game_idx];
        let (contempt, c_puct, fpu, forced_k, dirichlet, dirichlet_eps, perslot, verr_pow, q_fpu_w) =
            (old.contempt, old.c_puct, old.fpu_reduction, old.forced_playouts_k, old.add_dirichlet,
             old.dirichlet_eps, old.rep_search_perslot, old.value_err_power, old.q_fpu_weight);
        let mut fresh = SingleMcts::new_with_history(
            engine.board.clone(), engine.board_history.clone(),
            engine.position_history.clone());
        fresh.contempt = contempt;
        fresh.c_puct = c_puct;
        fresh.fpu_reduction = fpu;
        fresh.forced_playouts_k = forced_k;
        fresh.add_dirichlet = dirichlet;
        fresh.dirichlet_eps = dirichlet_eps;
        fresh.rep_search_perslot = perslot;
        fresh.value_err_power = verr_pow;
        fresh.q_fpu_weight = q_fpu_w;
        self.games[game_idx] = fresh;
        if game_idx < self.leaf_counts.len() { self.leaf_counts[game_idx] = 0; }
    }

    /// Collects leaves for inference.
    /// Returns an (N, TOTAL_INPUT_PLANES*80) = (N, 11120) array. target_sims_per_game
    /// `target_sims_per_game` is the per-move sim budget for best_move_is_decided
    /// (0 = no early stop). `min_sims_for_decided` sets the minimum new sims this
    /// move before early stop can fire (< 0 disables best_move_is_decided).
    #[pyo3(signature = (target_sims_per_game=0, min_sims_for_decided=0))]
    pub fn collect_leaves<'py>(
        &mut self,
        py: Python<'py>,
        target_sims_per_game: i32,
        min_sims_for_decided: i32,
    ) -> Bound<'py, PyArray2<f32>> {
        let cols = TOTAL_INPUT_PLANES * 80;
        let parallel = self.parallel_sims;
        let games = &mut self.games;
        let cache = if self.eval_cache.is_enabled() { Some(&self.eval_cache) } else { None };
        let (per_game, flat) = py.detach(|| pool().install(|| {
            let per_game: Vec<Vec<LeafEnc>> = games.par_iter_mut().map(|game| {
                if !game.can_search(target_sims_per_game, min_sims_for_decided) {
                    return Vec::new();
                }
                game.select_leaves_cached(parallel, cache)
            }).collect();
            let leaves: Vec<&LeafEnc> = per_game.iter().flatten().collect();
            let n = leaves.len() * cols;
            let mut flat: Vec<f32> = Vec::with_capacity(n);
            flat.spare_capacity_mut()[..n].par_chunks_mut(cols).zip(leaves.par_iter())
                .for_each(|(chunk, l)| {
                    chunk.fill(std::mem::MaybeUninit::new(0.0));
                    // SAFETY: the whole block was just initialised.
                    let t: &mut [f32] = unsafe { &mut *(chunk as *mut [std::mem::MaybeUninit<f32>] as *mut [f32]) };
                    let b = &l.history[0];
                    boards_to_tensor_slice(t, &l.history, &l.rep, b.side, b.halfmove_clock, b.castling);
                });
            // SAFETY: all n elements were written above.
            unsafe { flat.set_len(n); }
            (per_game, flat)
        }));
        let new_counts: Vec<usize> = per_game.iter().map(|v| v.len()).collect();
        let total: usize = new_counts.iter().sum();

        self.leaf_counts = new_counts;

        if total == 0 {
            Array2::<f32>::zeros((0, cols)).into_pyarray(py).into()
        } else {
            Array2::from_shape_vec((total, cols), flat)
            .expect("collect_leaves: shape mismatch")
            .into_pyarray(py)
            .into()
        }
    }

    /// True if at least one game can still accept search leaves (not finished,
    /// not terminal at root, and not decided under early-stop rules).
    #[pyo3(signature = (target_sims_per_game=0, min_sims_for_decided=0))]
    pub fn has_active_games(&mut self, target_sims_per_game: i32, min_sims_for_decided: i32) -> bool {
        self.games.iter_mut().any(|g| g.can_search(target_sims_per_game, min_sims_for_decided))
    }

    /// 64-bit position hashes of the pending leaves, in collect_leaves order, for the
    /// NN cache (history-independent key, like LC0 kCacheHistoryLength=0).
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

    /// Removes virtual loss and clears pending for games in [from, to) (error paths:
    /// otherwise vloss stays forever).
    pub(crate) fn drain_pending_vloss(&mut self, from: usize, to: usize) {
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
    #[pyo3(signature = (policies, values, draws, mlhs, batch_counts, value_errs=None, q_moves=None))]
    pub fn apply_inference_buffered(
        &mut self,
        py: Python<'_>,
        policies: PyReadonlyArray2<f32>,
        values: PyReadonlyArray1<f32>,
        draws: PyReadonlyArray1<f32>,
        mlhs: PyReadonlyArray1<f32>,
        batch_counts: Vec<usize>,
        value_errs: Option<PyReadonlyArray1<f32>>,
        q_moves: Option<PyReadonlyArray2<f32>>,
    ) {
        let pol_flat    = policies.as_slice().expect("policies must be C-contiguous");
        let val         = values.as_slice().expect("values must be contiguous");
        let drw         = draws.as_slice().expect("draws must be contiguous");
        let mlh         = mlhs.as_slice().expect("mlhs must be contiguous");
        let err_vec: Vec<f32> = match value_errs {
            Some(a) => a.as_slice().expect("value_errs must be contiguous").to_vec(),
            None => Vec::new(),
        };
        let err         = err_vec.as_slice();
        let shape       = policies.shape();
        let n_leaves    = shape[0];
        let policy_size = shape[1];
        let total: usize = batch_counts.iter().sum();

        let qm_shape_ok = match &q_moves {
            Some(qm) => {
                let qs = qm.shape();
                qs[0] == n_leaves && qs[1] == policy_size
            }
            None => true,
        };
        if total != n_leaves || val.len() != n_leaves || drw.len() != n_leaves || mlh.len() != n_leaves
            || (!err.is_empty() && err.len() != n_leaves) || !qm_shape_ok {
            // Python/Rust desync: a silent return would leave vloss on pending leaves.
            eprintln!(
                "apply_inference_buffered: size mismatch (batch_counts.sum={} n_leaves={} val.len={} drw.len={} mlh.len={} qm_ok={}) — resetting vloss",
                total, n_leaves, val.len(), drw.len(), mlh.len(), qm_shape_ok
            );
            let n = self.games.len();
            self.drain_pending_vloss(0, n);
            return;
        }
        let qm_slice: Option<&[f32]> = q_moves.as_ref().map(|a| a.as_slice().expect("q_moves must be C-contiguous"));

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
        let cache = if self.eval_cache.is_enabled() { Some(&self.eval_cache) } else { None };
        let run = |game: &mut SingleMcts, off: usize, count: usize, rng: &mut u64| {
            let e = if err.len() >= off + count { &err[off..off + count] } else { &[][..] };
            let qm_game = qm_slice.and_then(|qm| {
                let s = off * policy_size;
                let end = (off + count) * policy_size;
                if end <= qm.len() { Some(&qm[s..end]) } else { None }
            });
            game.apply_inference_flat_cached(
                &pol_flat[off * policy_size..(off + count) * policy_size], policy_size,
                &val[off..off + count], &drw[off..off + count], &mlh[off..off + count], e, qm_game, rng,
                cache,
            );
        };
        // Dirichlet noise is taken from the shared rng only when the root is expanded. Such
        // games run sequentially in the old order — the random stream is
        // the same as without parallelism; the others do not need the rng.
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

    /// Sparse visit-count policies: (policy_indices, visit_probs) for root moves with
    /// visits. Self-play hot path (30-80 floats instead of a dense 7000-vector).
    pub fn get_policies_sparse(&self) -> Vec<(Vec<i32>, Vec<f32>)> {
        self.games.iter().map(|g| g.get_policy_sparse()).collect()
    }

    /// Root value estimates (Q = P(W) - P(L)).
    pub fn get_values(&self) -> Vec<f32> {
        self.games.iter().map(|g| g.root_value()).collect()
    }

    /// Best move for EACH game taking proven outcomes into account. The training target
    /// stays the visit distribution — only the played move is
    /// substituted, the way the opening book does.
    pub fn get_best_moves(&self) -> Vec<i32> {
        self.games.iter().map(|g| g.best_move_idx()).collect()
    }

    /// Whether the root is marked terminal (proven by bounds) and the children's bounds:
    /// upper == -1 on a child = the child loses = WE win with this move.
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

    /// Counters of select() exit branches: [terminal, unexpanded, no children].
    pub fn get_select_exits(&self) -> Vec<(u64, u64, u64)> {
        self.games.iter().map(|g| (g.dbg[0], g.dbg[1], g.dbg[2])).collect()
    }

    /// Per-root-child stats for the Gumbel completed-Q policy target.
    /// One (policy_idxs, priors, visits, q_parent) tuple per game. Read-only.
    pub fn get_root_children_stats(&self) -> Vec<(Vec<i32>, Vec<f32>, Vec<i32>, Vec<f32>)> {
        self.games.iter().map(|g| g.get_root_children_stats()).collect()
    }

    /// Root draw probabilities D. WDL resign uses P(L) = (1 - Q - D) / 2.
    pub fn get_draws(&self) -> Vec<f32> {
        self.games.iter().map(|g| g.root_draw()).collect()
    }

    /// Game completion status.
    pub fn games_over(&mut self) -> Vec<bool> {
        self.games.iter_mut().map(|g| g.is_over()).collect()
    }

    /// Applies a move to one game (tree reuse), then re-noises the new root.
    pub fn make_move(&mut self, game_idx: usize, m_int: u32) {
        if game_idx < self.games.len() {
            self.games[game_idx].make_move(m_int);
            // Eval/FSF/lagged (add_dirichlet=false) keep a deterministic root.
            if self.games[game_idx].add_dirichlet {
                let rng = &mut self.rng;
                self.games[game_idx].renoise_root(rng);
            }
            // root changed → old snapshot is invalid
            self.games[game_idx].kld_reset();
        }
    }

    /// KLD early-exit gate: max KL(prev || curr) over active games, and the current
    /// distribution becomes the new snapshot. Returns +inf if any active game has no
    /// snapshot (the first call after make_move/init), so callers skip that result.
    pub fn kld_snapshot_and_check(&mut self) -> f32 {
        let mut max_kl = 0.0_f32;
        let mut has_prev = true;
        for g in &mut self.games {
            // Skip games that are already finished. Their root is terminal or has no visits,
            // and `kld_compute_gain` returns infinity on such a root — and one
            // finished game disabled the early exit for the whole batch until the end.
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

    /// Reset snapshots for all games.
    pub fn kld_reset_all(&mut self) {
        for g in &mut self.games { g.kld_reset(); }
    }

    pub fn num_games(&self) -> usize { self.games.len() }
}

}

#[cfg(feature = "python")]
pub(crate) use mcts::*;
