"""Self-play archive: keep everything and be able to query it.

Why separate from the training buffer. The buffer is a ring (1M positions by default); it forgets
the old and holds only what is being trained on RIGHT NOW: full-search positions
with an already blended value target. The archive solves another problem — keep the facts
from which any dataset can later be assembled: games ending in mate, Black wins,
short routs, fast-search positions. That is why the raw quantities (game result, root
evaluation) are stored here rather than ready-made training targets: the target
is rebuilt, the result is not.

Format — two files per iteration:

  boards_000291.f16   boards back to back, raw float16, no header
                      (new chunks are packed .fb, see below)
  meta_000291.npz     all other columns, each one small

Boards in a separate raw file for two reasons. First, it can be `np.memmap`-ed
without parsing a zip, i.e. read a sample from an archive larger than RAM — only
the requested rows land in memory. Second, it is written by appending during the
iteration, so peak memory does not grow with the number of games. On ZFS with zstd such a file
compresses about 65 times: the board is almost entirely zeros.

The unit of a query is a GAME. Selection runs over its properties (result, length, how it
ended), and positions are then taken from the selected games."""
import os
import re
import numpy as np

BOARDS_RE = re.compile(r"^boards_(\d+)\.(f16|fb)$")

# Packed boards (.fb): every encoder plane is binary except the halfmove
# counter (halfmove/100). A row = bits of the binary planes + 80 float16 numbers
# of that plane: 1540 bytes instead of 22,240. Rows where a "binary" plane
# is not 0/1 after all (or is -0.0) live whole in boards_N.fb.raw.npz — lossless.
_SQ = 80
_HM0, _HM1 = (8 * 17 + 1) * _SQ, (8 * 17 + 2) * _SQ
_F16_ONE = int(np.float16(1.0).view(np.uint16))
FB_BOARD_LEN = 139 * _SQ                # packing knows only this encoding


def _fb_layout(board_len):
    nbits = board_len - _SQ
    nbytes = (nbits + 7) // 8
    return nbits, nbytes, nbytes + 2 * _SQ


def pack_boards(b):
    """(m, board_len) float16 → (uint8 rows (m, stride), indices of exception rows)."""
    b = np.ascontiguousarray(b, dtype=np.float16)
    u = b.view(np.uint16)
    binary = np.concatenate([u[:, :_HM0], u[:, _HM1:]], axis=1)
    ok = ((binary == 0) | (binary == _F16_ONE)).all(axis=1)
    bits = np.packbits(binary != 0, axis=1)
    hm = np.ascontiguousarray(b[:, _HM0:_HM1]).view(np.uint8)
    return np.concatenate([bits, hm], axis=1), np.flatnonzero(~ok)


def unpack_boards(rows_u8, board_len):
    nbits, nbytes, _ = _fb_layout(board_len)
    bits = np.unpackbits(rows_u8[:, :nbytes], axis=1, count=nbits)
    out = np.empty((rows_u8.shape[0], board_len), dtype=np.float16)
    out[:, :_HM0] = bits[:, :_HM0]
    out[:, _HM0:_HM1] = np.ascontiguousarray(rows_u8[:, nbytes:]).view(np.float16)
    out[:, _HM1:] = bits[:, _HM0:]
    return out


class BoardFile:
    """Boards of one chunk by row index, in any format: bf[i] or bf[[i, j]]."""

    def __init__(self, meta_path, board_len):
        base = meta_path.replace("meta_", "boards_")[:-len(".npz")]
        self.path = next((base + e for e in (".fb", ".f16") if os.path.exists(base + e)), None)
        if self.path is None:
            raise FileNotFoundError(base)
        self.board_len = board_len

    def __getitem__(self, i):
        if np.isscalar(i):
            return read_board_rows(self.path, [int(i)], self.board_len)[0]
        return read_board_rows(self.path, i, self.board_len)


def read_board_rows(path, rows, board_len):
    """Boards of the rows `rows` from a chunk file of any format (.f16 or .fb)."""
    rows = np.asarray(rows, dtype=np.int64)
    if path.endswith(".f16"):
        n = os.path.getsize(path) // (2 * board_len)
        mm = np.memmap(path, dtype=np.float16, mode="r", shape=(n, board_len))
        return np.asarray(mm[rows])
    stride = _fb_layout(board_len)[2]
    n = os.path.getsize(path) // stride
    mm = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, stride))
    out = unpack_boards(np.asarray(mm[rows]), board_len)
    raw = path + ".raw.npz"
    if os.path.exists(raw):
        with np.load(raw) as z:
            where = {int(r): i for i, r in enumerate(z["rows"])}
            for j, r in enumerate(rows):
                i = where.get(int(r))
                if i is not None:
                    out[j] = z["boards"][i]
    return out

# How the game ended.
TERM_MATE = 0
TERM_RESIGN = 1
TERM_DRAW_RULE = 2      # draw by the rules, unspecified (old archive chunks)
TERM_LIMIT = 3          # hit max_game_length, outcome by material
TERM_ADJUDICATED = 4    # adjudicated by material
# Draws are split by reason: stalemate, 50 moves and insufficient material are
# different diagnoses. Before 16.09 all three were printed as one word, "stalemate".
TERM_STALEMATE = 5
TERM_FIFTY = 6
TERM_REPETITION = 7
TERM_MATERIAL = 8
TERM_NAMES = {TERM_MATE: "мат", TERM_RESIGN: "сдача",
              TERM_DRAW_RULE: "ничья по правилам (без уточнения)",
              TERM_LIMIT: "лимит ходов", TERM_ADJUDICATED: "судья",
              TERM_STALEMATE: "пат", TERM_FIFTY: "50 ходов",
              TERM_REPETITION: "троекратное повторение",
              TERM_MATERIAL: "недостаток материала"}
# draw_reason() in the engine → TERM_*
DRAW_REASON_TO_TERM = {0: TERM_STALEMATE, 1: TERM_FIFTY,
                       2: TERM_REPETITION, 3: TERM_MATERIAL}

SOURCE_SELFPLAY = 0
SOURCE_MATCH = 1        # net vs net (eval.py; usually 800 simulations), no resignation
SOURCE_FSF = 2          # net vs engine
SOURCE_HUMAN = 3        # a human game loaded from PGN — no policy
# A position from full opening enumeration: this is NOT a game, it has no
# outcome, and root_q holds the engine evaluation. Such records are excluded
# from book statistics, otherwise 800 thousand phantom draws flood the real outcomes.
SOURCE_BOOK = 4
SOURCE_NAMES = {0: "самоигра", 1: "матч сетей", 2: "против движка",
                3: "человек", 4: "перебор дебюта"}

# Position columns and their types. Kept as a list so the reader and writer
# do not drift apart.
POS_COLS = {
    "game": np.int32,     # which game it belongs to (index into the games table)
    "ply": np.int16,      # half-move number from the start of the game, zero-based
    "side": np.int8,      # side to move: 0 White, 1 Black
    "full": np.int8,      # 1 full search, 0 fast (playout cap)
    "root_q": np.float16, # root evaluation by the search, from the side to move's POV
    "root_d": np.float16, # draw probability by the search (-1 = none)
    # The move played, canonical policy index (-1 = unknown). Without it the
    # archive is incomplete: neither the game can be restored nor the future-head
    # target built, which needs the move two plies ahead.
    "move": np.int16,
    # The same move in BOARD coordinates: (from << 10) | (to << 3) | promotion.
    # The policy index for Black is computed on the flipped board, so it cannot
    # name the move in human terms — this one can.
    "move_raw": np.int32,
}
GAME_COLS = {
    "result": np.int8,    # +1 White wins, 0 draw, -1 Black wins
    "plies": np.int16,    # game length in plies
    "term": np.int8,      # TERM_*
    "iter": np.int32,     # training iteration
    # Where the game came from: SOURCE_*. Match games search deeper than self-play
    # and have no resignation at all, so a value label cannot be a false resignation.
    # But they are OFF-POLICY: other checkpoints played them, not the live buffer.
    "source": np.int8,
    # Who played each side — index into the `names` array from meta (-1 unknown).
    "white_id": np.int8,
    "black_id": np.int8,
    "playthrough": np.int8,   # 1 = the game was played without the right to resign
    # The ply at which resignation would have fired: the POSITION NUMBER, the same
    # as in the `ply` field of positions, so positions after the verdict can be taken
    # with one comparison. -1 = no verdict.
    "resign_ply": np.int16,
    # Who was resigning. It cannot be derived from the parity of the ply: the
    # counter in self-play increments BEFORE the threshold check, so parity ends up
    "resign_side": np.int8,   # shifted. 0 White, 1 Black, -1 no verdict.
}


# Open writers — so a signal handler can close them. Otherwise a process killed
# mid-iteration left boards_*.f16.tmp without meta, and everything played since
# the start of the iteration was lost.
_OPEN = []


def close_open_writers():
    """Close every archive opened by THIS process. Returns (files, rows).
    Called from a signal handler, so it swallows errors."""
    saved = rows = 0
    for w in list(_OPEN):
        if w._pid != os.getpid():
            continue
        try:
            n = w.close()
            if n:
                saved += 1
                rows += n
        except Exception:
            pass
    return saved, rows


class ArchiveWriter:
    """Writes one iteration. Boards are appended immediately, columns accumulate in lists
    (they are small) and go into meta as one piece in close()."""

    def __init__(self, directory, iteration, board_len, names=None):
        os.makedirs(directory, exist_ok=True)
        self.dir = directory
        self.iteration = int(iteration)
        self.board_len = int(board_len)
        # The archive is shared by all lines: an iteration number in a file name may
        # already be taken by another line, and os.replace would silently overwrite its
        # games. The number in the name is only the key of a boards/meta pair; the real iteration is in meta.
        fid = self.iteration
        while any(os.path.exists(os.path.join(directory, f"{pre}_{fid:06d}{ext}"))
                  for pre, ext in (("boards", ".f16"), ("boards", ".f16.tmp"),
                                   ("boards", ".fb"), ("boards", ".fb.tmp"),
                                   ("meta", ".npz"))):
            fid += 10_000_000
        self.file_id = fid
        self._packed = self.board_len == FB_BOARD_LEN
        ext = ".fb" if self._packed else ".f16"
        self._boards_path = os.path.join(directory, f"boards_{fid:06d}{ext}")
        self._stride = _fb_layout(self.board_len)[2] if self._packed else 2 * self.board_len
        self._raw = {}                       # row → the whole board (rare exceptions)
        self._tmp = self._boards_path + ".tmp"
        self._f = open(self._tmp, "wb")
        self.pos = {k: [] for k in POS_COLS}
        self.games = {k: [] for k in GAME_COLS}
        self.pol_idx = []
        self.pol_val = []
        self.rows = 0
        self._pid = os.getpid()
        self._closed = False
        _OPEN.append(self)
        # Player (checkpoint) names. Stored as strings once, games hold indices —
        # otherwise the name would repeat in every position.
        self.names = list(names or [])

    def name_id(self, name):
        """Name index, adding the name on first sight."""
        if name is None:
            return -1
        if name not in self.names:
            self.names.append(name)
        return self.names.index(name)

    def add_game(self, result, plies, term, playthrough, resign_ply, resign_side=-1,
                 source=SOURCE_SELFPLAY, white_id=-1, black_id=-1):
        """Create a game and return its index — it goes into the `game` field of positions."""
        self.games["result"].append(int(result))
        self.games["plies"].append(int(plies))
        self.games["term"].append(int(term))
        self.games["iter"].append(self.iteration)
        self.games["playthrough"].append(int(bool(playthrough)))
        self.games["resign_ply"].append(int(resign_ply))
        self.games["resign_side"].append(int(resign_side))
        self.games["source"].append(int(source))
        self.games["white_id"].append(int(white_id))
        self.games["black_id"].append(int(black_id))
        return len(self.games["result"]) - 1

    def add_position(self, board, pol_idx, pol_val, game, ply, side, full,
                     root_q, root_d, move=-1, move_raw=-1):
        b = np.asarray(board, dtype=np.float16)
        if b.size != self.board_len:
            raise ValueError(f"доска {b.size} элементов, ожидалось {self.board_len}")
        if self._packed:
            row, bad = pack_boards(b.reshape(1, -1))
            if bad.size:
                self._raw[self.rows] = b.reshape(-1).copy()
            self._f.write(row.tobytes())
        else:
            self._f.write(b.tobytes())
        self.rows += 1
        self.pol_idx.append(np.asarray(pol_idx, dtype=np.int16))
        self.pol_val.append(np.asarray(pol_val, dtype=np.float16))
        self.pos["game"].append(game)
        self.pos["ply"].append(ply)
        self.pos["side"].append(side)
        self.pos["full"].append(1 if full else 0)
        self.pos["root_q"].append(root_q)
        self.pos["root_d"].append(-1.0 if root_d is None else root_d)
        self.pos["move"].append(-1 if move is None else move)
        self.pos["move_raw"].append(-1 if move_raw is None else move_raw)

    def close(self):
        """Append meta and make the files visible. An empty iteration leaves
        nothing behind."""
        if self._closed:
            return 0
        self._closed = True
        if self in _OPEN:
            _OPEN.remove(self)
        self._f.close()
        # A signal can arrive between writing a board and adding its columns:
        # then the file has one more row than the columns. We cut by the common length.
        n_cols = min([len(v) for v in self.pos.values()] + [len(self.pol_idx)])
        if n_cols < self.rows:
            os.truncate(self._tmp, n_cols * self._stride)
            self.rows = n_cols
            self._raw = {r: v for r, v in self._raw.items() if r < n_cols}
        if self.rows == 0:
            os.remove(self._tmp)
            return 0
        n = self.rows
        max_k = max((len(a) for a in self.pol_idx), default=0)
        pi = np.full((n, max_k), -1, dtype=np.int16)
        pv = np.zeros((n, max_k), dtype=np.float16)
        for i, (a, b) in enumerate(zip(self.pol_idx, self.pol_val)):
            pi[i, :len(a)] = a
            pv[i, :len(b)] = b
        out = {"pol_idx": pi, "pol_val": pv,
               "board_len": np.asarray([self.board_len], dtype=np.int32),
               "names": np.asarray(self.names or [""], dtype="<U64")}
        for k, dt in POS_COLS.items():
            out[k] = np.asarray(self.pos[k], dtype=dt)
        for k, dt in GAME_COLS.items():
            out["g_" + k] = np.asarray(self.games[k], dtype=dt)
        meta = os.path.join(self.dir, f"meta_{self.file_id:06d}.npz")
        tmp_meta = meta + ".tmp.npz"        # savez appends .npz itself if it is missing
        np.savez(tmp_meta, **out)
        # meta first, then boards: the reader enumerates chunks by boards_*, and while
        # this file does not exist an unfinished pair will not be found.
        os.replace(tmp_meta, meta)
        if self._raw:
            rr = sorted(self._raw)
            np.savez(self._boards_path + ".raw.tmp.npz", rows=np.asarray(rr, dtype=np.int64),
                     boards=np.stack([self._raw[r] for r in rr]))
            os.replace(self._boards_path + ".raw.tmp.npz", self._boards_path + ".raw.npz")
        os.replace(self._tmp, self._boards_path)
        return n


class Archive:
    """Reading and selection. Columns and policy are kept in memory (position columns
    ~18 bytes per position), boards are not read until asked for: `boards()`
    takes only the selected rows through memmap."""

    def __init__(self, directory):
        self.dir = directory
        self.shards = []            # (number from the file name, path to the boards, dict of meta columns)
        games = {k: [] for k in GAME_COLS}
        pos = {k: [] for k in POS_COLS}
        shard_id, row_in_shard, game_off = [], [], 0
        names = sorted(n for n in os.listdir(directory) if BOARDS_RE.match(n)) \
            if os.path.isdir(directory) else []
        for si, name in enumerate(names):
            it = int(BOARDS_RE.match(name).group(1))
            meta_path = os.path.join(directory, f"meta_{it:06d}.npz")
            # A chunk being converted to .fb exists in both formats — take one.
            if name.endswith(".f16") and os.path.exists(os.path.join(directory, f"boards_{it:06d}.fb")):
                continue
            if not os.path.exists(meta_path):
                continue
            with np.load(meta_path) as z:
                m = {k: z[k] for k in z.files}
            # Chunks written before the column appeared are read as "unknown"
            # rather than breaking the reading of the whole archive.
            n_rows = m["game"].shape[0]
            for col, dt in POS_COLS.items():
                if col not in m:
                    m[col] = np.full(n_rows, -1, dtype=dt)
            for col, dt in GAME_COLS.items():
                if "g_" + col not in m:
                    m["g_" + col] = np.full(m["g_result"].shape[0], -1, dtype=dt)
            self.shards.append((it, os.path.join(directory, name), m))
            n = m["game"].shape[0]
            for k in POS_COLS:
                pos[k].append(m[k])
            for k in GAME_COLS:
                games[k].append(m["g_" + k])
            # Game indices are local to the chunk — we shift them into global numbering.
            pos["game"][-1] = pos["game"][-1].astype(np.int64) + game_off
            game_off += m["g_result"].shape[0]
            shard_id.append(np.full(n, len(self.shards) - 1, dtype=np.int32))
            row_in_shard.append(np.arange(n, dtype=np.int64))
        if not self.shards:
            raise FileNotFoundError(f"в {directory} нет ни одного куска архива")
        self.g = {k: np.concatenate(v) for k, v in games.items()}
        self.p = {k: np.concatenate(v) for k, v in pos.items()}
        self._shard = np.concatenate(shard_id)
        self._row = np.concatenate(row_in_shard)
        self.board_len = int(self.shards[0][2]["board_len"][0])

    # ── selection ────────────────────────────────────────────────────────────

    def games_where(self, result=None, term=None, min_plies=None, max_plies=None,
                    plies=None, moves=None, playthrough=None, iters=None,
                    false_resign=None, decisive=None, source=None):
        """Mask over games.

        result      +1 / 0 / -1 or a list
        term        TERM_* or a list
        moves       the number of the FULL move on which the game ended (34 → 67-68
                    plies); a range (a, b) is allowed
        plies       exact length in plies, a number or (a, b)
        decisive    True — decisive games only
        false_resign True — played-out games where the resign verdict turned out
                    wrong (the side did not lose)"""
        m = np.ones(self.g["result"].shape[0], dtype=bool)
        def _in(col, val):
            nonlocal m
            if val is None:
                return
            v = np.atleast_1d(np.asarray(val))
            m &= np.isin(self.g[col], v)
        _in("result", result)
        _in("term", term)
        _in("iter", iters)
        _in("source", source)
        if playthrough is not None:
            m &= self.g["playthrough"] == int(bool(playthrough))
        if decisive:
            m &= self.g["result"] != 0
        if min_plies is not None:
            m &= self.g["plies"] >= min_plies
        if max_plies is not None:
            m &= self.g["plies"] <= max_plies
        if plies is not None:
            lo, hi = plies if isinstance(plies, (tuple, list)) else (plies, plies)
            m &= (self.g["plies"] >= lo) & (self.g["plies"] <= hi)
        if moves is not None:
            lo, hi = moves if isinstance(moves, (tuple, list)) else (moves, moves)
            # Move n is plies 2n-1 and 2n.
            m &= (self.g["plies"] >= 2 * lo - 1) & (self.g["plies"] <= 2 * hi)
        if false_resign:
            # The verdict is correct if the condemned side really lost.
            side = self.g["resign_side"]
            verdict_ok = np.where(side == 0, self.g["result"] < 0,
                                  self.g["result"] > 0)
            m &= ((self.g["playthrough"] == 1) & (self.g["resign_ply"] >= 0)
                  & (~verdict_ok))
        return m

    def positions_where(self, game_mask=None, full=None, side=None,
                        min_ply=None, max_ply=None, outcome=None):
        """Mask over positions. `outcome` is the result from the POV of THE SIDE THAT MOVES:
        "win" / "loss" / "draw"; this way "won"/"lost" positions are selected regardless of colour."""
        m = np.ones(self.p["game"].shape[0], dtype=bool)
        if game_mask is not None:
            m &= game_mask[self.p["game"]]
        if full is not None:
            m &= self.p["full"] == int(bool(full))
        if side is not None:
            m &= self.p["side"] == int(side)
        if min_ply is not None:
            m &= self.p["ply"] >= min_ply
        if max_ply is not None:
            m &= self.p["ply"] <= max_ply
        if outcome is not None:
            r = self.g["result"][self.p["game"]]
            pov = np.where(self.p["side"] == 0, r, -r)   # outcome from the side to move's POV
            m &= {"win": pov > 0, "loss": pov < 0, "draw": pov == 0}[outcome]
        return m

    # ── reading ──────────────────────────────────────────────────────────────

    def boards(self, mask, batch=8192):
        """Boards of the selected positions, (k, board_len) float16. Read through
        memmap in chunks: only the result lands in RAM, the archive itself can be
        arbitrarily larger than memory."""
        idx = np.flatnonzero(mask)
        out = np.empty((idx.size, self.board_len), dtype=np.float16)
        if idx.size == 0:
            return out
        shards = self._shard[idx]
        by_shard = np.argsort(shards, kind="stable")
        sorted_shards = shards[by_shard]
        uniq_shards, starts = np.unique(sorted_shards, return_index=True)
        ends = np.append(starts[1:], idx.size)
        for si, s0, s1 in zip(uniq_shards, starts, ends):
            dest = by_shard[s0:s1]
            sel = idx[dest]
            path = self.shards[int(si)][1]
            local = self._row[sel]
            order = np.argsort(local)          # sequential reading from disk
            for a in range(0, order.size, batch):
                sl = order[a:a + batch]
                out[dest[sl]] = read_board_rows(path, local[sl], self.board_len)
        return out

    def policy(self, mask):
        """Sparse policy of the selected positions: a list of pairs (indices, weights)."""
        idx = np.flatnonzero(mask)
        out = []
        if idx.size == 0:
            return out
        shards = self._shard[idx]
        by_shard = np.argsort(shards, kind="stable")
        sorted_shards = shards[by_shard]
        uniq_shards, starts = np.unique(sorted_shards, return_index=True)
        ends = np.append(starts[1:], idx.size)
        for si, s0, s1 in zip(uniq_shards, starts, ends):
            sel = idx[by_shard[s0:s1]]
            m = self.shards[int(si)][2]
            for r in self._row[sel]:
                pi, pv = m["pol_idx"][r], m["pol_val"][r]
                k = pi >= 0
                out.append((pi[k], pv[k]))
        return out

    # ── database: lookup by position ─────────────────────────────────────────

    def position_keys(self, mask=None):
        """Position key for every row: a hash of the piece placement ONLY, without
        history and without counters. Two records with one key are the same position
        on the board reached from different games."""
        import hashlib
        n_total = self.p["game"].shape[0]
        if mask is None:
            mask_bool = np.ones(n_total, dtype=bool)
            idx = np.arange(n_total)
        else:
            mask_bool = np.asarray(mask, dtype=bool)
            idx = np.flatnonzero(mask_bool)
        b = self.boards(mask_bool)
        piece_planes = 16 * 80          # 8 own + 8 opponent, current position
        return idx, np.array([hashlib.blake2b(row[:piece_planes].tobytes(),
                                              digest_size=8).digest()
                              for row in b])

    def book_from(self, mask=None, min_games=2):
        """Opening/endgame book derived from the games.

        For every position seen at least `min_games` times: which moves were played from
        it, how many times and with what split of wins/draws/losses.
        This is not a list of someone's recommendations but statistics of what was actually
        played and how it ended — like the explorer on chess websites.

        Everything is counted FROM THE POV OF THE SIDE THAT MOVES: a "win" in a Black move
        record means a Black win. Otherwise moves of both colours cannot be mixed in
        one table.

        Returns: position key → {"n", "w","d","l", "side",
        "moves": {move_in_board_coordinates: {"n","w","d","l"}}}."""
        if mask is None:
            mask = np.ones(self.p["game"].shape[0], dtype=bool)
        # Enumeration records have no outcome — in statistics they would count as draws.
        mask = mask & (self.g["source"][self.p["game"]] != SOURCE_BOOK)
        idx, keys = self.position_keys(mask)
        side = self.p["side"][idx]
        raw = self.p["move_raw"][idx]
        move_idx = self.p["move"][idx]
        res = self.g["result"][self.p["game"][idx]]
        pov = np.where(side == 0, res, -res)        # outcome from the side to move's POV
        out = {}
        for i, k in enumerate(keys):
            e = out.setdefault(k, {"n": 0, "w": 0, "d": 0, "l": 0,
                                   "side": int(side[i]), "moves": {}})
            kind = "w" if pov[i] > 0 else ("l" if pov[i] < 0 else "d")
            e["n"] += 1
            e[kind] += 1
            mv = int(raw[i])
            if mv < 0:
                # Chunks from before the column: the move is reconstructed from the
                # canonical index, except promotions.
                mv = idx_to_move(move_idx[i], side[i])
                if mv is None:
                    continue
            m = e["moves"].setdefault(mv, {"n": 0, "w": 0, "d": 0, "l": 0})
            m["n"] += 1
            m[kind] += 1
        return {k: v for k, v in out.items() if v["n"] >= min_games}


    def summary(self):
        n_g = self.g["result"].shape[0]
        n_p = self.p["game"].shape[0]
        lines = [f"архив: {n_g:,} партий, {n_p:,} позиций, "
                 f"итерации {self.g['iter'].min()}–{self.g['iter'].max()}"]
        for t, name in TERM_NAMES.items():
            c = int((self.g["term"] == t).sum())
            if c:
                lines.append(f"  {name}: {c:,} ({100.0*c/n_g:.1f}%)")
        full = int((self.p["full"] == 1).sum())
        lines.append(f"  позиций полного поиска {full:,}, быстрых {n_p-full:,}")
        return "\n".join(lines).replace(",", " ")
def archive_moves(directory, moves, result, source, white="?", black="?",
                  engine=None, iteration=None):
    """Record one game from a list of UCI moves. Returns the number of positions.

    The common path for everything that plays games but does not compute a visit
    distribution: timed play, CLI, GUI, PGN import. Such positions have no policy.
    An illegal move aborts the recording: better to skip a game than to write
    garbage."""
    import time as _t
    from capablanca_engine import CapablancaEngine
    eng = engine or CapablancaEngine()
    board_len = int(np.asarray(eng.get_board_tensor()).size)
    w = ArchiveWriter(directory,
                      int(_t.time()) % 1000000 if iteration is None else iteration,
                      board_len)
    rows = []
    for uci in moves:
        mv = _uci_to_move(eng, uci)
        if mv is None:
            return 0
        rows.append((np.asarray(eng.get_board_tensor(), dtype=np.float32),
                     eng.side_to_move(), mv))
        eng.make_move_int(mv)
    if not rows:
        return 0
    if result is None:
        result = int(eng.game_result()) if eng.is_game_over() else 0
    if eng.is_game_over():
        term = (TERM_MATE if abs(result) > 0.5
                else DRAW_REASON_TO_TERM.get(eng.draw_reason(), TERM_DRAW_RULE))
    else:
        term = TERM_LIMIT
    g = w.add_game(result=int(result), plies=len(rows), term=term, playthrough=0,
                   resign_ply=-1, source=source,
                   white_id=w.name_id(white), black_id=w.name_id(black))
    for ply, (board, side, mv) in enumerate(rows):
        w.add_position(board, [], [], game=g, ply=ply, side=side, full=False,
                       root_q=0.0, root_d=-1.0, move=-1, move_raw=int(mv))
    return w.close()


def _uci_to_move(eng, uci):
    for m in eng.get_legal_moves_int():
        if move_to_uci(m & ~0b111 | (m & 0b111)) == uci:
            return m
    return None


def idx_to_move(idx, side):
    """Canonical policy index → move in board coordinates.

    A normal move is encoded as `from * 80 + to` on the board rotated towards
    the side to move, so it is reversible: mirror back when side == 1. Promotions
    (index ≥ 6400) store only files, not squares, and cannot be restored — None is
    returned for them.

    Needed to name moves in archive chunks written before the `move_raw` column
    existed: there the index is present, the board coordinates are not."""
    idx = int(idx)
    if idx < 0 or idx >= 6400:
        return None
    f, t = idx // 80, idx % 80
    if side == 1:                       # undo the canonical flip
        f = (7 - f // 10) * 10 + f % 10
        t = (7 - t // 10) * 10 + t % 10
    return (f << 10) | (t << 3)


PROMO_CHARS = [None, None, 'n', 'b', 'r', 'q', 'a', 'c']


def move_to_uci(m):
    """Move in board coordinates → a string like e2e4 / f7f8q. The board is 10 squares
    wide, so a square = rank*10 + file."""
    if m is None or m < 0:
        return "?"
    promo = m & 0b111
    t = (m >> 3) & 0x7F
    f = (m >> 10) & 0x7F
    s = (f"{chr(ord('a') + f % 10)}{f // 10 + 1}"
         f"{chr(ord('a') + t % 10)}{t // 10 + 1}")
    # The promotion code = piece index PLUS ONE (2 knight … 7 chancellor), so the
    # string starts with two empty slots. A table shifted by one called a knight a
    # bishop and silently lost the chancellor.
    return s + PROMO_CHARS[promo] if 0 < promo < len(PROMO_CHARS) else s
