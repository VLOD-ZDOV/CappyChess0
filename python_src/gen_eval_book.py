#!/usr/bin/env python3
"""Generate a balanced 8-ply Capablanca opening/early-middlegame book via Fairy-Stockfish NNUE.

Each line is 8 UCI moves (4 full moves, White to move) verified to be non-terminal
and within |eval| <= max_cp centipawns at `eval_nodes` FSF NNUE nodes.
"""
import argparse
import multiprocessing as mp
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capablanca_engine import CapablancaEngine
from train import FairyStockfishWrapper, _uci_to_int, _int_to_uci

FSF_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "fairy-stockfish-largeboard_x86-64-bmi2")

_WORKER_FSF = None
_WORKER_ARGS = None


def _init_worker(fsf_path: str, random_plies: int, total_plies: int,
                 play_nodes: int, eval_nodes: int, max_cp: int, base_seed: int):
    global _WORKER_FSF, _WORKER_ARGS
    try:
        os.nice(5)
    except OSError:
        pass
    _WORKER_FSF = FairyStockfishWrapper(fsf_path)
    _WORKER_ARGS = (random_plies, total_plies, play_nodes, eval_nodes, max_cp, base_seed)


def _try_one(task_id: int):
    random_plies, total_plies, play_nodes, eval_nodes, max_cp, base_seed = _WORKER_ARGS
    rng = random.Random(base_seed + task_id * 104729)
    eng = CapablancaEngine()
    uci_hist = []

    for ply in range(total_plies):
        if eng.is_game_over():
            return None
        legal = eng.get_legal_moves_int()
        if not legal:
            return None
        if ply < random_plies:
            mv = rng.choice(legal)
            uci = _int_to_uci(mv)
        else:
            uci, _ = _WORKER_FSF.best_move(uci_hist, nodes=play_nodes)
            mv = _uci_to_int(uci, eng)
            if mv is None:
                return None
        if not eng.make_move_int(mv):
            return None
        uci_hist.append(uci)

    if eng.is_game_over() or len(eng.get_legal_moves_int()) < 10:
        return None

    _, cp = _WORKER_FSF.best_move(uci_hist, nodes=eval_nodes)
    if abs(cp) > max_cp:
        return None

    sig = int(eng.position_hash())
    return (" ".join(uci_hist), cp, sig)


def _verify_one(line: str):
    _, cp = _WORKER_FSF.best_move(line.split(), nodes=_WORKER_ARGS[3])
    return (line, cp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "books", "balanced_8ply.txt"))
    ap.add_argument("--verify", action="store_true",
                    help="Re-verify existing --out book at --eval-nodes and filter |cp| > --max-cp")
    ap.add_argument("--count", type=int, default=250)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--random-plies", type=int, default=4)
    ap.add_argument("--total-plies", type=int, default=8)
    ap.add_argument("--play-nodes", type=int, default=2000)
    ap.add_argument("--eval-nodes", type=int, default=20000)
    ap.add_argument("--max-cp", type=int, default=30)
    ap.add_argument("--fsf-path", default=FSF_DEFAULT)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.total_plies % 2 != 0:
        raise ValueError("--total-plies must be even so all games start with White to move")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.time()
    seen = set()
    lines = []
    cps = []

    with mp.Pool(
        processes=args.workers,
        initializer=_init_worker,
        initargs=(args.fsf_path, args.random_plies, args.total_plies,
                  args.play_nodes, args.eval_nodes, args.max_cp, args.seed),
    ) as pool:
        if args.verify:
            with open(args.out, "r", encoding="utf-8") as f:
                existing = [l.strip() for l in f if l.strip()]
            res = pool.map(_verify_one, existing)
            kept = [(l, cp) for l, cp in res if abs(cp) <= args.max_cp]
            dropped = [(l, cp) for l, cp in res if abs(cp) > args.max_cp]
            lines = [l for l, _ in kept]
            cps = [cp for _, cp in kept]
            print(f"Verified {len(existing)} lines at {args.eval_nodes} nodes: "
                  f"kept {len(kept)}, dropped {len(dropped)} "
                  f"(max dropped |cp|={max((abs(c) for _, c in dropped), default=0)})", flush=True)
        else:
            task_id = 0
            batch_sz = args.workers * 16
            while len(lines) < args.count:
                results = pool.map(_try_one, range(task_id, task_id + batch_sz))
                task_id += batch_sz
                for r in results:
                    if r is None:
                        continue
                    line, cp, sig = r
                    if sig in seen:
                        continue
                    seen.add(sig)
                    lines.append(line)
                    cps.append(cp)
                    if len(lines) >= args.count:
                        break
                print(f"  generated {len(lines)}/{args.count} (tried {task_id}, {time.time()-t0:.1f}s)", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    avg_abs_cp = sum(abs(c) for c in cps) / max(1, len(cps))
    print(f"Saved {len(lines)} balanced {args.total_plies}-ply openings to {args.out} "
          f"(avg |cp|={avg_abs_cp:.1f}, max |cp|={max(abs(c) for c in cps)}) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
