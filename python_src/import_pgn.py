#!/usr/bin/env python
"""Loading games from PGN (or a plain list of moves) into the archive.

    python import_pgn.py checkpoints_v11/archive games.pgn [more.pgn ...]

Why a separate path: games played by a human in the GUI or taken from outside
arrive as a list of moves — without a visit distribution and without search evaluations. They
cannot be used as a policy target, but they are a full GAME RECORD:
position, move played, result. That is enough for the book, for statistics and for
position selection.

So they are marked as source = human, and their policy is empty — a reader of the
archive sees it at once and will not confuse them with self-play.

The format parsed is the one the GUI understands: tokens that look like a UCI move
(`e2e4`, `f7f8q`) are taken, while move numbers, bracket headers, comments and
result signs are skipped."""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import archive as A                                   # noqa: E402
from capablanca_engine import CapablancaEngine        # noqa: E402

MOVE_RE = re.compile(r"^[a-j][1-8][a-j][1-8][nbrqac]?$")
RESULT = {"1-0": 1, "0-1": -1, "1/2-1/2": 0, "½-½": 0, "*": None}


def parse(text):
    """→ a list of (moves, result). Games are separated by the result line."""
    games, moves, result = [], [], None
    text = re.sub(r"\{[^}]*\}", " ", text)          # comments
    for tok in text.split():
        if tok.startswith("["):
            continue
        if tok in RESULT:
            result = RESULT[tok]
            if moves:
                games.append((moves, result))
                moves, result = [], None
            continue
        t = tok.rstrip(".").lower()
        t = t.split(".")[-1]                         # «12.e2e4»
        if MOVE_RE.match(t):
            moves.append(t)
    if moves:
        games.append((moves, result))
    return games


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    adir, files = sys.argv[1], sys.argv[2:]
    total_g = total_p = skipped = 0
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0][:60]
        for moves, result in parse(open(path, errors="ignore").read()):
            n = A.archive_moves(adir, moves, result, A.SOURCE_HUMAN,
                                white=name, black=name)
            if n:
                total_g += 1
                total_p += n
            else:
                skipped += 1
    print(f"загружено {total_g} партий, {total_p} позиций"
          + (f"; пропущено {skipped} (ход не разобран)" if skipped else ""))
    return 0


if __name__ == "__main__":
    main()
