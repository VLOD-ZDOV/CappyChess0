# train.py — AlphaZero training loop for Capablanca Chess.
#
# One iteration = self-play (Rust MCTS + GPU inference) → replay buffer →
# supervised steps on sampled batches → checkpoint. Optional extras, all
# opt-in from the CLI: Fairy-Stockfish curriculum, a lagged-checkpoint
# opponent, distillation from a teacher buffer.
#
# Everything the loop needs lives in `Config`; `train(cfg)` is importable and
# does not read argparse state.

import hashlib
import os
import sys
import shutil
import signal
import time
import pickle
import random
import subprocess
from collections import deque
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from compile_cache import configure_compile_cache
configure_compile_cache()

import archive as archive_mod
import buffer_io
import torch
import torch.nn as nn
import torch.nn.functional as F

# The CPU side is Rust tree descent plus sparse-policy assembly, not matrix work:
# throughput is flat across every torch thread count tried, while the default
# pool busy-waits and burns cores. Fewer threads also keep a co-running eval or
# GUI from costing throughput (measured -30% under contention).
# See docs/experiments/cpu_threads.md. Override with OMP_NUM_THREADS.
if "OMP_NUM_THREADS" not in os.environ:
    torch.set_num_threads(2)
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


class ModelEMA:
    """Exponential moving average of model weights, used for self-play.

    `decay` is per train step (shadow moves by 1-decay toward the live weights);
    train() derives it from ema_window_iters unless ema_decay is set.
    """
    def __init__(self, model, decay=0.999):
        import torch
        self.decay = decay
        src = model._orig_mod if hasattr(model, '_orig_mod') else model
        self.shadow = {k: v.clone().detach() for k, v in src.state_dict().items()}

    def update(self, model):
        import torch
        src = model._orig_mod if hasattr(model, '_orig_mod') else model
        with torch.no_grad():
            fs, fv, os_, ov = [], [], [], []
            for k, v in src.state_dict().items():
                if k not in self.shadow: continue
                if self.shadow[k].dtype.is_floating_point:
                    fs.append(self.shadow[k])
                    fv.append(v.detach().to(self.shadow[k].dtype))
                else:
                    os_.append(self.shadow[k])
                    ov.append(v.detach())
            # One foreach instead of a hundred tiny kernels: the same lerp, bit-exact.
            if fs:
                torch._foreach_lerp_(fs, fv, 1.0 - self.decay)
            for s, v in zip(os_, ov):
                s.copy_(v)

    def apply_to(self, model):
        src = model._orig_mod if hasattr(model, '_orig_mod') else model
        src.load_state_dict(self.shadow, strict=False)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        for k in self.shadow:
            if k in sd and sd[k].shape == self.shadow[k].shape:
                self.shadow[k].copy_(sd[k])


class LaggedOpponentPool:
    """Weight snapshots of past iterations, used as weaker opponents.

    A snapshot is taken every `interval` iterations; the pool keeps the newest
    `max_snapshots`. Older snapshots are sampled more often.
    """

    def __init__(self, max_snapshots: int = 5):
        self.max_snapshots = max_snapshots
        self.snapshots: List[Tuple[int, dict]] = []  # (iter, cpu_state_dict)

    def maybe_save(self, net, iteration: int, interval: int):
        if interval <= 0 or iteration % interval != 0:
            return
        src = net._orig_mod if hasattr(net, '_orig_mod') else net
        sd = {k: v.clone().cpu() for k, v in src.state_dict().items()}
        self.snapshots.append((iteration, sd))
        if len(self.snapshots) > self.max_snapshots:
            self.snapshots.pop(0)
        print(f"  📸 Lagged pool: iter {iteration} сохранён ({len(self.snapshots)}/{self.max_snapshots})")

    def sample(self):
        """Returns (iteration, state_dict), weighting older snapshots more heavily."""
        if not self.snapshots:
            return None
        n = len(self.snapshots)
        weights = np.array([n - i for i in range(n)], dtype=np.float64)
        weights /= weights.sum()
        idx = int(np.random.choice(n, p=weights))
        return self.snapshots[idx]

    def __len__(self):
        return len(self.snapshots)


# ─────────────────────────────────────────────────────────────────────────────
# Fairy-Stockfish integration (optional, activated via --fsf-path)
# ─────────────────────────────────────────────────────────────────────────────

def get_fsf_schedule(iteration: int, base_self_play: int):
    """Returns (self_games, fsf_games_this_iter, fsf_every) for the given iteration.

    The historical counts were tuned at base_self_play=128. Scale them with the
    configured budget instead of silently overriding --games.
    """
    if iteration < 30:
        self_games = 9 * base_self_play
        fsf_games = max(1, round(base_self_play * 269 / 128)) if base_self_play > 0 else 0
        return self_games, (fsf_games if iteration % 3 == 0 else 0), 3
    elif iteration < 50:
        self_games = 18 * base_self_play
        fsf_games = max(1, round(base_self_play * 288 / 128)) if base_self_play > 0 else 0
        return self_games, (fsf_games if iteration % 5 == 0 else 0), 5
    else:
        return base_self_play, 0, 0


_PROMO_CHARS = {2: 'n', 3: 'b', 4: 'r', 5: 'q', 6: 'a', 7: 'c'}

def _int_to_uci(m: int) -> str:
    p_val = m & 0b111
    t = (m >> 3) & 0x7F
    f = (m >> 10) & 0x7F
    uci = f"{chr(ord('a') + f%10)}{f//10+1}{chr(ord('a') + t%10)}{t//10+1}"
    if p_val in _PROMO_CHARS:
        uci += _PROMO_CHARS[p_val]
    return uci


def _uci_to_int(uci: str, engine):
    """Resolve a UCI string against the engine's legal moves. None if illegal."""
    for m in engine.get_legal_moves_int():
        if _int_to_uci(m) == uci:
            return m
    return None


class FairyStockfishWrapper:
    """UCI wrapper around Fairy-Stockfish for the Capablanca variant."""
    def __init__(self, path: str, skill: int = None, elo: int = None):
        """skill / elo — the real strength knobs of the engine.

        `go nodes N` barely weakens it: even at N=1 the engine answers with a
        static evaluation plus qsearch and beats everything we trained, clean
        (0 of 64 at 96% against Random). There are no steps between Random and FSF.
        `Skill Level` (-20..20) and `UCI_LimitStrength`+`UCI_Elo` (500..2850) give
        a proper ladder. See docs/experiments/fsf_ladder.md."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Fairy-Stockfish не найден: {path}")
        self.proc = subprocess.Popen(
            [path], universal_newlines=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=1,
        )
        self._send("uci");          self._wait("uciok")
        self._send("setoption name UCI_Variant value capablanca")
        # Without the NNUE file the engine evaluates classically and is +417 Elo weaker
        # than itself (measured 19.09, 22 wins out of 24). The file sits next to the binary.
        _net = os.path.join(os.path.dirname(os.path.abspath(path)),
                            "capablanca-bb644ef32758.nnue")
        if os.path.exists(_net):
            self._send(f"setoption name EvalFile value {_net}")
        if skill is not None:
            self._send(f"setoption name Skill Level value {int(skill)}")
        if elo is not None:
            self._send("setoption name UCI_LimitStrength value true")
            self._send(f"setoption name UCI_Elo value {int(elo)}")
        self._send("isready");      self._wait("readyok")

    def _send(self, cmd: str):
        self.proc.stdin.write(cmd + "\n"); self.proc.stdin.flush()

    def _wait(self, target: str) -> str:
        while True:
            raw = self.proc.stdout.readline()
            if not raw:  # EOF — FSF process died; don't spin forever
                raise RuntimeError("Fairy-Stockfish process closed unexpectedly")
            line = raw.strip()
            if target in line: return line

    def best_move(self, uci_history, nodes: int) -> tuple:
        """Returns (move_uci, score_cp) where score_cp is from side-to-move perspective.
        score_cp > 0 means the side to move (FSF) is winning."""
        moves = " ".join(uci_history) if uci_history else ""
        self._send("position startpos" + (f" moves {moves}" if moves else ""))
        self._send(f"go nodes {nodes}")
        score_cp = 0
        while True:
            raw = self.proc.stdout.readline()
            if not raw:
                raise RuntimeError("Fairy-Stockfish process closed unexpectedly")
            line = raw.strip()
            if line.startswith("info"):
                parts = line.split()
                if "score" in parts:
                    si = parts.index("score")
                    if si + 2 < len(parts):
                        if parts[si + 1] == "cp":
                            try: score_cp = int(parts[si + 2])
                            except ValueError: pass
                        elif parts[si + 1] == "mate":
                            try: score_cp = 9999 if int(parts[si + 2]) > 0 else -9999
                            except ValueError: pass
            elif line.startswith("bestmove"):
                return line.split()[1], score_cp

    def close(self):
        try: self._send("quit"); self.proc.wait(timeout=3)
        except: self.proc.kill()


def _load_book_openings(cfg, count: int):
    """Book lines where WHITE is ahead by the engine evaluation.

    The engine evaluation is overstated in magnitude, but its direction is right (checked
    with engine-vs-itself games: 80% for White against 30% in the control). So it is fine
    for selection, but must not go into the labels."""
    import json
    try:
        with open(cfg.book_path) as f:
            lines = json.load(f)["lines"]
    except Exception as e:
        print(f"  ⚠️  Книга не прочитана ({e}) — партии от книжных стартов пропущены")
        return []
    bad_for_black = [l["moves"] for l in lines if l.get("eval", 0.0) >= cfg.book_min_eval]
    if not bad_for_black:
        return []
    return [random.choice(bad_for_black) for _ in range(count)]


_CONFIG_DEFAULT = object()


def generate_fsf_games(net, device, cfg, num_games: int, fsf_path: str,
                       fsf_nodes: int, mcts_sims: int = 100,
                       openings=None, nn_side_fixed=None, value_alpha=None,
                       fsf_skill=_CONFIG_DEFAULT, fsf_elo=_CONFIG_DEFAULT):
    """Plays num_games against an external opponent; only the NN's positions are saved.

    fsf_nodes == 0 : random mover. Value = game result.
    fsf_nodes >= 1 : Fairy-Stockfish. Value = alpha * fsf_eval + (1-alpha) * result,
                     fsf_eval = -tanh(score_cp/400) taken from the opponent's
                     reply to each NN move (a dense per-position signal).

    Games run in batches with tree reuse; FSF is one serial UCI process, so its
    plies are queried game by game, but the NN plies go to the GPU as one batch.
    All games in a batch share `nn_side`; the side alternates between batches.
    Returns (samples, nn_wins, nn_draws, nn_losses).
    """
    # Weight of the engine evaluation in the value target. For book starts the caller
    # sets zero: measured 16.09 — engine evaluations in the opening are overstated
    # about tenfold (+7.22 where the truth is ~+240 Elo), and in the labels they spoil the value head.
    fsf_value_alpha = (value_alpha if value_alpha is not None
                       else getattr(cfg, 'fsf_value_alpha', 0.7))
    fsf_noise_prob  = getattr(cfg, 'fsf_noise_prob', 0.0)
    use_random = (fsf_nodes == 0)
    opp_label = "Random" if use_random else f"FSF-{fsf_nodes}"
    # Games against the engine are games too: they go into the archive marked as
    # foreign so they are not confused with self-play. A policy exists only on the
    # NETWORK's moves: we have no visit distribution for the engine.
    arch_fsf = None
    if getattr(cfg, "archive_dir", ""):
        arch_fsf = archive_mod.ArchiveWriter(
            cfg.archive_dir, 900000 + (int(time.time()) % 90000),
            int(np.asarray(CapablancaEngine().get_board_tensor()).size))
    fsf = None
    if not use_random:
        try:
            skill = (getattr(cfg, 'fsf_skill', None)
                     if fsf_skill is _CONFIG_DEFAULT else fsf_skill)
            elo = (getattr(cfg, 'fsf_elo', None)
                   if fsf_elo is _CONFIG_DEFAULT else fsf_elo)
            fsf = FairyStockfishWrapper(fsf_path, skill=skill, elo=elo)
        except Exception as e:
            print(f"  ❌ FSF: {e}")
            if arch_fsf is not None:
                arch_fsf.close()
            return [], 0, 0, 0

    # >=2 batches so `nn_side = b % 2` still splits the colours ~50/50;
    # one giant batch would play every game as the same side.
    batch_sz = max(1, min(cfg.mcts_batch, (num_games + 1) // 2))
    mcts = _make_mcts(net, cfg, device, batch_sz, add_dirichlet=False)

    all_samples = []
    wins = draws = losses = errors = 0
    nn_wins = nn_draws = nn_losses = 0
    num_batches = (num_games + batch_sz - 1) // batch_sz

    for b in range(num_batches):
        n = min(batch_sz, num_games - b * batch_sz)
        # Network side: usually alternates per batch, but for book starts it is
        # set from outside — there the network always takes the WORSE side so the
        # teacher shows it a loss. It must not take the better side: the network does not
        # convert an advantage (measured 16.09: 60% where the engine takes 80%), and it
        # would learn "a good position is a bad one".
        nn_side = nn_side_fixed if nn_side_fixed is not None else b % 2
        engines = [CapablancaEngine() for _ in range(n)]
        uci_history = [[] for _ in range(n)]
        start_ply = 0
        if openings is not None:
            for g in range(n):
                for uci in openings[(b * batch_sz + g) % len(openings)]:
                    mv = _uci_to_int(uci, engines[g])
                    if mv is None:
                        break
                    engines[g].make_move_int(mv)
                    uci_history[g].append(uci)
            # A single game-wide ply chooses which side the network plays in this
            # batch. Trim every line to the shortest valid prefix so an illegal UCI
            # move (or just a different line length) cannot desynchronise sides/MLH.
            start_ply = min((len(h) for h in uci_history), default=0)
            if any(len(h) != start_ply for h in uci_history):
                engines = [CapablancaEngine() for _ in range(n)]
                for g in range(n):
                    prefix = uci_history[g][:start_ply]
                    for uci in prefix:
                        mv = _uci_to_int(uci, engines[g])
                        assert mv is not None and engines[g].make_move_int(mv)
                    uci_history[g] = prefix
        tree = mcts.new_tree(engines)

        # NN positions only: [board, sparse_pol, side, ply, root_q, root_d, fsf_eval, move].
        # fsf_eval is filled when the opponent replies; score_cp > 0 means the
        # mover (FSF) is winning, so the NN's view is -tanh(cp/400).
        positions = [[] for _ in range(n)]
        # Counters start at the book ply, otherwise the moves-left target drifts
        # by the length of the opening: it is computed as total_plies - ply.
        game_plies = [start_ply] * n
        adjudicated = [None] * n
        broken = [False] * n
        active = list(range(n))
        move_num = start_ply

        while active and move_num < cfg.max_game_length:
            is_nn = (move_num % 2) == nn_side
            new_active = []

            if is_nn:
                mcts.run_search(tree, mcts_sims)
                sparse_pols = tree.get_policies_sparse()
                vals = np.asarray(tree.get_values(), dtype=np.float32)
                draw_ps = np.asarray(tree.get_draws(), dtype=np.float32)

            for g in active:
                eng = engines[g]
                legal = eng.get_legal_moves_int()
                if not legal:
                    tree.set_game_finished(g)
                    continue

                if is_nn:
                    side = eng.side_to_move()
                    pol_idx, pol_val = sparse_pols[g]
                    pol_lookup = {int(i): float(v) for i, v in zip(pol_idx, pol_val)}
                    legal_idx = np.asarray([
                        eng.move_int_to_policy_idx(m) for m in legal
                        if eng.move_int_to_policy_idx(m) is not None
                    ], dtype=np.int16)
                    positions[g].append([
                        np.asarray(eng.get_board_tensor(), dtype=np.float32),
                        (np.asarray(pol_idx, dtype=np.int16),
                         np.asarray(pol_val, dtype=np.float16)),
                        side, move_num,
                        float(vals[g]) if g < len(vals) else None,
                        float(draw_ps[g]) if g < len(draw_ps) else None,
                        None, -1, legal_idx,
                    ])
                    move = _sample_move_from_policy(eng, pol_lookup, legal, tau=cfg.opponent_temperature)
                    positions[g][-1][7] = int(move)
                elif use_random:
                    move = int(np.random.choice(legal))
                else:
                    # fsf_noise_prob > 0: FSF occasionally plays at random →
                    # a softened opponent. No eval recorded for a random move.
                    if fsf_noise_prob > 0.0 and np.random.random() < fsf_noise_prob:
                        move = int(np.random.choice(legal))
                    else:
                        uci, score_cp = fsf.best_move(uci_history[g], nodes=fsf_nodes)
                        if uci == "(none)":
                            broken[g] = True
                            tree.set_game_finished(g)
                            continue
                        move = _uci_to_int(uci, eng)
                        if move is None:
                            errors += 1
                            broken[g] = True
                            tree.set_game_finished(g)
                            continue
                        if positions[g] and positions[g][-1][6] is None:
                            positions[g][-1][6] = -float(np.tanh(score_cp / 400.0))

                eng.make_move_int(move)
                uci_history[g].append(_int_to_uci(move))
                tree.make_move(g, move)
                game_plies[g] += 1
                if eng.is_game_over():
                    tree.set_game_finished(g)
                    continue
                adj = eng.adjudication_result() if cfg.adjudicate else None
                if adj is not None and cfg.adjudicate_q_gate > 0.0:
                    # Gate only on positions evaluated by the network this ply;
                    # after an opponent move the next NN search will re-check it.
                    if not is_nn:
                        adj = None
                    else:
                        root_v_raw = float(vals[g]) if g < len(vals) else 0.0
                        root_v_white = root_v_raw if side == 0 else -root_v_raw
                        if root_v_white * adj < cfg.adjudicate_q_gate:
                            adj = None
                if adj is not None:
                    adjudicated[g] = adj
                    tree.set_game_finished(g)
                else:
                    new_active.append(g)

            active = new_active
            move_num += 1

        for g, eng in enumerate(engines):
            if broken[g]:
                continue
            result = _finish_result(cfg, eng, adjudicated[g])
            if result > 0.5:    wins   += 1
            elif result < -0.5: losses += 1
            else:               draws  += 1
            nn_result = result if nn_side == 0 else -result
            if nn_result > 0.5:    nn_wins   += 1
            elif nn_result < -0.5: nn_losses += 1
            else:                  nn_draws  += 1

            total_plies = game_plies[g]
            if arch_fsf is not None and positions[g]:
                term = (archive_mod.TERM_MATE if abs(result) > 0.5
                        else archive_mod.DRAW_REASON_TO_TERM.get(
                            eng.draw_reason(), archive_mod.TERM_DRAW_RULE)
                        ) if eng.is_game_over() else archive_mod.TERM_LIMIT
                nn_name = os.path.basename(getattr(cfg, "_arch_net_name", "") or "сеть")
                g_id = arch_fsf.add_game(
                    result=int(round(result)) if abs(result) > 0.5 else 0,
                    plies=total_plies, term=term, playthrough=0, resign_ply=-1,
                    source=archive_mod.SOURCE_FSF,
                    white_id=arch_fsf.name_id(nn_name if nn_side == 0 else opp_label),
                    black_id=arch_fsf.name_id(opp_label if nn_side == 0 else nn_name))
                for row in positions[g]:
                    arch_fsf.add_position(row[0], row[1][0], row[1][1], game=g_id,
                                          ply=row[3], side=row[2], full=True,
                                          root_q=row[4] or 0.0, root_d=row[5],
                                          move=-1, move_raw=row[7])
            for board_np, pol_sparse, side, ply, root_q, root_d, fsf_eval, _mv, legal_idx in positions[g]:
                z = result if side == 0 else -result
                if not use_random and fsf_eval is not None:
                    # Mix FSF's dense positional eval with the game result.
                    z = fsf_value_alpha * fsf_eval + (1.0 - fsf_value_alpha) * z
                v, draw_target = _blend_value(cfg, z, root_q, root_d, result)
                remaining = max(0, total_plies - ply)
                mlh_norm = min(1.0, remaining / MLH_PLY_NORM)
                all_samples.append(pack_sample_sparse(
                    board_np, pol_sparse, float(v), float(mlh_norm),
                    -1, float(draw_target), legal_idx))

    if arch_fsf is not None:
        n_a = arch_fsf.close()
        print(f"  📚 В архив записано {n_a} позиций партий против движка")
    if fsf is not None:
        fsf.close()
    print(f"  {opp_label}: {num_games-errors} партий | бел={wins} чёрн={losses} ничьи={draws} "
          f"ошибки={errors} | NN: +{nn_wins}/={nn_draws}/-{nn_losses} "
          f"| {len(all_samples)} позиций")
    return all_samples, nn_wins, nn_draws, nn_losses


def _sample_move_from_policy(eng, pol_lookup, legal, tau: float = 0.8):
    """Pick a move from a sparse root policy with temperature `tau`."""
    raw = np.array([pol_lookup.get(eng.move_int_to_policy_idx(m), 0.0)
                    for m in legal], dtype=np.float64)
    if not np.isfinite(raw).all() or raw.max(initial=0.0) <= 0.0:
        return int(np.random.choice(legal))
    raw = np.power(np.maximum(raw, 1e-8), 1.0 / tau)
    s = raw.sum()
    probs = raw / s if s > 0 else np.ones(len(legal)) / len(legal)
    return int(np.random.choice(legal, p=probs))


def _blend_value(cfg, z: float, root_q, root_d, result: float):
    """Value target (1-w)*z + w*root_Q, plus the matching WDL draw target.

    Returns (value, draw_target); draw_target < 0 means "reconstruct the WDL
    from the value". Shared by the opponent generators and generate_games.
    """
    if cfg.value_q_weight <= 0.0 or root_q is None:
        return z, -1.0
    w = cfg.value_q_weight
    v = (1.0 - w) * z + w * float(root_q)
    if root_d is None:
        return v, -1.0
    z_is_draw = 1.0 if abs(result) < 1e-6 else 0.0
    return v, (1.0 - w) * z_is_draw + w * float(root_d)


def _finish_result(cfg, eng, adjudicated):
    if adjudicated is not None:
        return float(adjudicated)
    if eng.is_game_over():
        return float(eng.game_result())
    return 0.0 if cfg.timeout_as_draw else float(eng.material_result())


def generate_lagged_games(net, lagged_sd: dict, cfg, device: "torch.device",
                           num_games: int, mcts_sims: int = 50):
    """Plays the current model against an old checkpoint (lagged_sd).

    Current network: Dirichlet noise on; lagged network: none. Only positions
    played by the CURRENT network are saved.

    Batched with tree reuse (the old one-game-at-a-time loop with a fresh tree
    every ply measured ~4.7x slower: 37.8 vs 8.0 ms per half-move on
    256ch×15+4tb at 100 sims). All games in a batch share `nn_side`, so one GPU
    call serves them all; the side alternates between batches.

    Returns: (samples, cur_wins, cur_draws, cur_losses)
    """
    arch_fsf = None
    if getattr(cfg, "archive_dir", ""):
        arch_fsf = archive_mod.ArchiveWriter(
            cfg.archive_dir, 700000 + (int(time.time()) % 90000),
            int(np.asarray(CapablancaEngine().get_board_tensor()).size))

    from model import CapablancaNet

    lagged_net = CapablancaNet(**cfg.model_kwargs()).to(device)
    lagged_net.load_state_dict(lagged_sd, strict=False)
    lagged_net.eval()

    # >=2 batches so `nn_side = b % 2` still splits the colours ~50/50;
    # one giant batch would play every game as the same side.
    batch_sz = max(1, min(cfg.mcts_batch, (num_games + 1) // 2))
    mcts_cur = _make_mcts(net, cfg, device, batch_sz, add_dirichlet=True)
    mcts_lag = _make_mcts(lagged_net, cfg, device, batch_sz, add_dirichlet=False)

    all_samples = []
    cur_wins = cur_draws = cur_losses = 0
    num_batches = (num_games + batch_sz - 1) // batch_sz

    for b in range(num_batches):
        n = min(batch_sz, num_games - b * batch_sz)
        nn_side = b % 2                      # whole batch plays the same colour
        engines = [CapablancaEngine() for _ in range(n)]
        # Two trees over the same games: one per network. Both get every move
        # applied so their roots stay on the real game position.
        tree_cur = mcts_cur.new_tree(engines)
        tree_lag = mcts_lag.new_tree(engines)

        positions = [[] for _ in range(n)]   # (board, sparse_pol, side, ply, q, d)
        game_plies = [0] * n                 # per-game length; batches end ragged
        adjudicated = [None] * n
        active = list(range(n))
        move_num = 0

        while active and move_num < cfg.max_game_length:
            is_current = (move_num % 2) == nn_side
            searcher = mcts_cur if is_current else mcts_lag
            tree = tree_cur if is_current else tree_lag
            searcher.run_search(tree, mcts_sims)
            sparse_pols = tree.get_policies_sparse()
            vals = np.asarray(tree.get_values(), dtype=np.float32)
            draws = np.asarray(tree.get_draws(), dtype=np.float32)

            new_active = []
            for g in active:
                eng = engines[g]
                legal = eng.get_legal_moves_int()
                if not legal:
                    tree_cur.set_game_finished(g); tree_lag.set_game_finished(g)
                    continue
                side = eng.side_to_move()
                pol_idx, pol_val = sparse_pols[g]
                pol_lookup = {int(i): float(v) for i, v in zip(pol_idx, pol_val)}

                if is_current:
                    legal_idx = np.asarray([
                        eng.move_int_to_policy_idx(m) for m in legal
                        if eng.move_int_to_policy_idx(m) is not None
                    ], dtype=np.int16)
                    positions[g].append((
                        np.asarray(eng.get_board_tensor(), dtype=np.float32),
                        (np.asarray(pol_idx, dtype=np.int16),
                         np.asarray(pol_val, dtype=np.float16)),
                        side, move_num,
                        float(vals[g]) if g < len(vals) else None,
                        float(draws[g]) if g < len(draws) else None,
                        legal_idx,
                    ))

                move = _sample_move_from_policy(eng, pol_lookup, legal, tau=cfg.opponent_temperature)
                eng.make_move_int(move)
                game_plies[g] += 1
                tree_cur.make_move(g, move)   # keep BOTH trees on the real position
                tree_lag.make_move(g, move)
                if eng.is_game_over():
                    tree_cur.set_game_finished(g); tree_lag.set_game_finished(g)
                    continue
                adj = eng.adjudication_result() if cfg.adjudicate else None
                if adj is not None and cfg.adjudicate_q_gate > 0.0:
                    root_v_raw = float(vals[g]) if g < len(vals) else 0.0
                    root_v_white = root_v_raw if side == 0 else -root_v_raw
                    if root_v_white * adj < cfg.adjudicate_q_gate:
                        adj = None
                if adj is not None:
                    adjudicated[g] = adj
                    tree_cur.set_game_finished(g); tree_lag.set_game_finished(g)
                else:
                    new_active.append(g)

            active = new_active
            move_num += 1

        for g, eng in enumerate(engines):
            result = _finish_result(cfg, eng, adjudicated[g])
            cur_result = result if nn_side == 0 else -result
            if cur_result > 0.5:    cur_wins   += 1
            elif cur_result < -0.5: cur_losses += 1
            else:                   cur_draws  += 1

            total_plies = game_plies[g]
            if arch_fsf is not None and positions[g]:
                term = (archive_mod.TERM_MATE if abs(result) > 0.5
                        else archive_mod.DRAW_REASON_TO_TERM.get(
                            eng.draw_reason(), archive_mod.TERM_DRAW_RULE)
                        ) if eng.is_game_over() else archive_mod.TERM_LIMIT
                g_id = arch_fsf.add_game(
                    result=int(round(result)) if abs(result) > 0.5 else 0,
                    plies=total_plies, term=term, playthrough=0, resign_ply=-1,
                    source=archive_mod.SOURCE_MATCH,
                    white_id=arch_fsf.name_id("сеть" if nn_side == 0 else "отстающая"),
                    black_id=arch_fsf.name_id("отстающая" if nn_side == 0 else "сеть"))
                for row in positions[g]:
                    arch_fsf.add_position(row[0], row[1][0], row[1][1], game=g_id,
                                          ply=row[3], side=row[2], full=True,
                                          root_q=row[4] or 0.0, root_d=row[5])
            for board_np, pol_sparse, side, ply, root_q, root_d, legal_idx in positions[g]:
                z = result if side == 0 else -result
                v, draw_target = _blend_value(cfg, z, root_q, root_d, result)
                remaining = max(0, total_plies - ply)
                mlh_norm = min(1.0, remaining / MLH_PLY_NORM)
                all_samples.append(pack_sample_sparse(
                    board_np, pol_sparse, float(v), float(mlh_norm),
                    -1, float(draw_target), legal_idx))

    if arch_fsf is not None:
        n_a = arch_fsf.close()
        print(f"  📚 В архив записано {n_a} позиций партий против отстающей сети")
    del lagged_net
    total = cur_wins + cur_draws + cur_losses
    wr = (cur_wins + 0.5 * cur_draws) / total if total > 0 else 0.0
    print(f"  Lagged NN: {num_games} партий | NN: +{cur_wins}/={cur_draws}/-{cur_losses} "
          f"| wr={wr:.1%} | {len(all_samples)} позиций")
    return all_samples, cur_wins, cur_draws, cur_losses

from model import (CapablancaNet, architecture_dict, architecture_hash,
                   architecture_mismatch, build_net_from_state_dict,
                   compute_attack_maps_gpu, hl_gauss_targets)
from mcts import UltraFastMCTS

try:
    from capablanca_engine import CapablancaEngine, RustMCTS
except ImportError:
    raise ImportError("capablanca_engine not found. Build with: maturin develop --release")

# NVIDIA optimizations
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
# TF32 for any FP32 GEMM not covered by autocast (fallback paths, gradient ops).
torch.set_float32_matmul_precision('high')
# Permits reduced-precision reductions inside BF16 matmuls (PyTorch default).
try:
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
except AttributeError:
    pass  # older PyTorch version

# ── Configuration ─────────────────────────────────────────────────────────────

@dataclass
class Config:
    # Model
    num_channels: int = 64
    num_res_blocks: int = 5
    # LC0 BT3+ style: transformer blocks with RPB (relative position bias) after
    # the ResNet tower, so any two squares connect in one step. 0 = pure ResNet.
    num_transformer_blocks: int = 2
    transformer_heads: int = 8
    enable_mlh: bool = True
    # Future move head (LC0 BT4-inspired): predicts our move 2 half-moves ahead.
    # Auxiliary task for the trunk; not used at inference.
    enable_future: bool = True

    # BT5-style trim. Defaults keep the legacy architecture so existing
    # checkpoints load unchanged; flip only for a fresh run or a distillation.
    qkv_bias: bool = True            # False → drop QKV bias (~5% faster inference)
    use_rmsnorm: bool = False        # True  → RMSNorm instead of LayerNorm
    piece_embed_dim: int = 0         # >0    → per-square Linear(16 → N) added to input

    # Modern-transformer stack from LLM practice. All default-off (they change
    # the architecture: fresh run or distillation only).
    qk_norm: bool = False        # RMSNorm on Q and K before the dot product
    gated_attention: bool = False  # per-head sigmoid gate after SDPA
    swiglu: bool = False         # gated FFN instead of Linear→Mish→Linear
    smolgen_dim: int = 0         # >0 → Smolgen with a vector of this size
    attn_policy: bool = False    # bilinear from→to policy head instead of Linear(C*80, 7000)
    ffn_mult: int = 2                # FFN multiplier in transformer blocks
    restricted_policy: bool = False  # policy head only on the 2672 reachable indices
    abs_pos_embed: bool = False      # absolute 80xC position on the token stream
    wide_value: bool = False         # value head 32ch->512 instead of 8ch->256
    num_registers: int = 0       # extra learnable non-square tokens for the transformer
    value_residual: bool = False # ResFormer: mix layer-0 values into later layers
    hyper_streams: int = 0       # mHC: widen the residual into N streams (0 = plain residual)
    dca_k: int = 0               # DeepCrossAttention: first + pooled + last-k outputs (0 = off)
    res_block_type: str = "default"  # "default" or nested "bottleneck"
    global_pool_interval: int = 0     # add pooled channel mixing every N ResBlocks
    res_branch_zero_init: bool = False  # zero the last norm of each ResBlock branch
    smolgen_mode: str = "dense"
    ray_scan: bool = False
    attn_value_head: bool = False
    kv_heads: int = 0
    ffn_mult_schedule: str = ""
    interleave_conv: bool = False
    loop_blocks: int = 0
    early_exit_layer: int = 0
    enable_attack_head: bool = False
    enable_hl_gauss_value: bool = False
    enable_q_head: bool = False
    canon_layers: bool = False
    enable_optimistic_policy: bool = False
    enable_value_error_head: bool = False
    enable_mtp: bool = False
    los_bias: bool = False
    policy_optimism: float = 0.0
    spectral_clip_every: int = 0
    spectral_max_ratio: float = 2.5
    blunder_replay_alpha: float = 0.0
    qat: bool = False
    qat_calib_batches: int = 16
    # "adamw" or "muon" (Muon on 2D weights, AdamW on everything else).
    optimizer: str = "adamw"
    # Muon's update is unit-scale, so its LR (~1e-2) is on a different scale
    # from AdamW's (~1e-3); annealed on the same cosine.
    muon_lr: float = 2e-2

    # Self-play
    simulations: int = 100

    # Playout Cap Randomization: a fast_sim_fraction share of moves is searched
    # with fast_simulations instead of simulations. With
    # playout_cap_train_only_full=True only full-search positions enter the buffer.
    fast_simulations: int = 80
    fast_sim_fraction: float = 0.75
    playout_cap_train_only_full: bool = True
    c_puct: float = 1.745  # Rust engine default; applied explicitly in every generator
    opening_plies: int = 0            # force the first N plies by enumeration
    random_plies: int = 0             # random plies on top of the enumerated ones
    random_plies_fraction: float = 0.5
    # RGSC: start a share of games from archive positions with high |root_q - z|.
    archive_restart_fraction: float = 0.0
    archive_restart_pool: str = ""
    # Ply-cap value target: replace material_result() at max_game_length with search root Q.
    timeout_search_target: bool = False
    timeout_search_sims: int = 200
    temperature_moves: int = 50       # more exploration early in the game
    temperature: float = 1.0          # tau for first temperature_moves moves (1.0 = proportional to visit counts)
    temperature_late: float = 0.0     # tau after a 20-ply linear ramp past temperature_moves; 0.0 = hard argmax
    entropy_temp_ctrl: bool = True    # raise temperature when visit entropy drops below threshold
    games_per_iter: int = 128
    max_game_length: int = 300  # ply
    # A game that has played this many plies in a row is removed from the pool and
    # queued: it is finished later while another game takes the slot.
    # 0 = off. Measured 15.09: threshold 150 gives ~6% speed by itself,
    # and together with slot refill up to a 19% ceiling.
    park_after_plies: int = 0
    # Share of the iteration's games that start from a book position KNOWN to be
    # bad for the network and are played against the engine teacher. Cures the
    # measured blindness of the value head in the opening: the network calls equal
    # positions that are really about 390 Elo apart. 0 = off.
    book_path: str = ""
    book_fraction: float = 0.0
    book_min_eval: float = 1.5      # which lines count as bad for Black
    book_fsf_nodes: int = 20000     # the teacher must win but not crush
    # Separate path to the engine: the shared `fsf_path` enables the old phased curriculum.
    book_fsf_path: str = "fairy-stockfish-largeboard_x86-64-bmi2"
    # Park the rest of the pool when there are no new games in the iteration and
    # fewer than half the slots are alive: in that mode a leaf costs twice as much.
    park_tail: bool = False
    mcts_batch: int = 128
    # Groups of games by mcts_batch, each with its own tree: while the GPU computes
    # one batch, the CPU prepares the next. 1 = the old sequential loop.
    selfplay_groups: int = 1
    mcts_parallel_sims: int = 8  # keep >= 12 sequential PUCT rounds at the default 100 sims
    # torch.compile mode for inference net: None / 'default' / 'reduce-overhead' / 'max-autotune'.
    # None = no compilation (fast start). NOT 'reduce-overhead' on Blackwell: CUDA graphs crash there.
    compile_inference: Optional[str] = None

    # KLD early exit (Lc0 smart pruning): the search stops when the largest
    # per-visit KL(prev || curr) / Δsims over all live games is < kld_threshold
    # and visits >= kld_min_sims_frac * total.
    # Measured on 64-game batches: per-visit gain falls from ~1.4e-2 (step 7/13)
    # to ~4-7e-3 (step 11/13); 5e-3 saves 15-20% sims on simple positions and
    # leaves hard ones untouched. Rarely triggers with simulations<200.
    # 0 = disable.
    kld_threshold: float = 5e-3
    kld_check_every: int = 2             # check KL every N parallel-steps (2*32=64 sims between snapshots)
    kld_min_sims_frac: float = 0.30      # minimum 30% of full sims are mandatory
    kld_enabled: bool = True

    # Training
    batch_size: int = 512
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    train_steps: int = 200
    min_train_steps: int = 20
    value_loss_weight: float = 1.0
    # Value target = (1-w)*game_outcome_z + w*MCTS_root_Q (KataGo/LC0), applied
    # at self-play time. 0.0 = pure z (high variance).
    value_q_weight: float = 0.0
    # True = rebalance each training batch to ~33/33/33 W/D/L (sample_balanced).
    # False = natural outcome distribution (KataGo/LC0 style); balancing
    # partially undoes the calibration the Q-blend buys.
    value_balance: bool = True
    # Policy target: "visits" (visit-count distribution) or "gumbel" (completed-Q
    # improved policy, Danihelka 2022). Only the stored TARGET changes; move
    # selection stays on visit counts.
    policy_target_mode: str = "visits"
    gumbel_maxvisit_init: float = 50.0
    gumbel_value_scale: float = 0.1
    # KataGo policy surprise weighting: 0.0 = uniform, 0.5 = 50% uniform + 50% KL/mean(KL).
    policy_surprise_alpha: float = 0.0
    forced_playouts_k: float = 0.0
    rust_eval_cache: int = 0
    kl_anchor: Optional[str] = None
    kl_anchor_weight: float = 0.0
    kl_anchor_min_weight: float = 0.02
    kl_anchor_decay_iters: int = 0
    # Mask policy logits to the legal moves stored with each sample. Old samples
    # without the mask keep the legacy full-7000 softmax.
    legal_policy_mask: bool = False
    # Adjudicate clearly-decided games early (Rust adjudication_result: material
    # balance ≥8, halfmove clock ≥20, ≥15 full moves). Changes training data.
    adjudicate: bool = False
    # Q-gate for adjudication (lc0-style): adjudicate only if the network's root
    # value (white POV) · verdict ≥ gate; guards against fortresses and
    # compensation. 0 = material-only.
    adjudicate_q_gate: float = 0.5
    # Per-slot repetition planes during search (matches the training encoding).
    # False = slot-0-only. Changes search-time NN inputs.
    rep_search_perslot: bool = False
    # Root Dirichlet mixture weight used by Rust MCTS.
    dirichlet_eps: float = 0.35
    # Move-sampling temperature in FSF and lagged games (kept separate from self-play).
    opponent_temperature: float = 0.8
    # LC0 MLH loss weight (0.1 is the lc0 value).
    mlh_loss_weight: float = 0.1
    # Future move loss weight. Auxiliary — keep small.
    future_loss_weight: float = 0.15
    # 3-ply sequential MTP loss weight (train-only; 0% inference overhead).
    mtp_loss_weight: float = 0.20

    # Distillation: N epochs of supervised training on the loaded buffer BEFORE
    # self-play; a buffer from a strong old network is the teacher data. 0 = off.
    pretrain_epochs: int = 0
    pretrain_only: bool = False  # exit immediately after distillation (skip self-play loop)

    # Self-play inference through TensorRT instead of torch.compile: 1.40x measured
    # on 14.09, the best move agrees in 100% of positions. The engine is rebuilt every
    # iteration for the fresh weights (export + build — tens of seconds). In self-play
    # the result is −18% (project_trt_selfplay), hence off.
    trt_inference: bool = False
    cuda_engine: bool = False
    # Search pessimism towards unvisited moves. None = the engine default (0.33).
    # IN PLAY a high value is proven by a match (15.09: 1.0 against 0.33 — 60.2%,
    # about +72 Elo). In SELF-PLAY this is NOT the same thing: the policy target is
    # the visit distribution itself, and sharpening it moves the target towards what
    # the network already thinks. Change only after a separate measurement.
    fpu: float = None
    # Uncertainty-weighted backup: weight = 1/(0.05 + value_err)^power (0=off).
    value_err_weight_power: float = 0.0
    # Per-move Q(s,a) FPU blend weight in [0, 1] (0=off).
    q_fpu_weight: float = 0.0
    policy_temp: float = 1.0
    buffer_max: int = 1_000_000
    buffer_min_to_train: int = 10_000

    # Resignation: a side resigns after resign_consec consecutive own moves, from
    # resign_min_move on, where P(L) > resign_wdl_threshold OR Q < resign_threshold
    # (the Q test covers old checkpoints with D=0). Before resign_warmup_iters the
    # stricter *_early values apply, protecting against a weak net's eval errors.
    resign_threshold: float = -0.95   # Q threshold (final) — fallback if no WDL
    resign_threshold_early: float = -0.99  # Q threshold on early iterations
    resign_warmup_iters: int = 30     # iterations before switching to resign_threshold
    resign_consec: int = 3            # consecutive moves below threshold
    resign_min_move: int = 20         # don't resign before this move
    # WDL-based resign (LC0-style). Q alone confuses a hard draw with a loss
    # (q=-0.95 may be P(D)=0.95, P(L)=0.05); P(L) = (1-Q-D)/2 does not.
    resign_wdl_threshold: float = 0.85
    resign_wdl_early: float = 0.95    # stricter on early iterations
    lr_restarts: bool = False
    # Resign playthrough (LC0 tournament.cc:388).
    # Share of games played WITHOUT the right to resign. Needed twice over: they give
    # endgames the network would not otherwise see (8% of games end by mate, 82% by
    # resignation), and they also measure the share of false resignations. The price is
    # games three times longer: resignation cuts a game ~137 plies before the end.
    resign_playthrough: float = 0.10
    # Archive directory for self-play. Empty — no archive (behaviour as before).
    archive_dir: str = ""
    # Seed of the Rust search RNG. None — from the clock, as before. Set only
    # by tests and A/B runs where two runs must be compared directly.
    search_seed: Optional[int] = None

    # Infrastructure
    device: str = "cuda"
    checkpoint_dir: str = "checkpoints"
    # Stop after this many iterations (counting from start_iter). 0 = run forever.
    # For A/B arms that must do the SAME number of iterations.
    max_iters: int = 0
    # latest.pth (~440 MB a write, most of a run's disk traffic) can live only
    # in a RAM directory such as /tmp. Disk then gets the numbered checkpoints
    # (save_every) plus a copy of latest.pth on SIGTERM/SIGINT and at the end
    # of the run. Resume takes the highest iteration: a crashed process leaves
    # the RAM copy, a crashed machine loses at most save_every iterations.
    # None = write latest.pth to checkpoint_dir every iteration.
    latest_dir: Optional[str] = None
    # Seed for torch/numpy. -1 = leave both alone. Set it for ablations, so
    # arms do not also differ by weight init and self-play RNG.
    seed: int = -1
    save_every: int = 5
    log_every: int = 50

    # When changing --lr on restart, pass --reset-scheduler so the scheduler
    # starts a new cycle rather than continuing mid-cycle
    reset_scheduler: bool = False
    reset_optimizer: bool = False
    # New checkpoints store the architecture. Intentional architecture A/B runs
    # may warm-start from a different shape only with this explicit override.
    allow_arch_mismatch: bool = False

    # policy_loss below this threshold = collapse — checkpoint not saved
    collapse_threshold: float = 0.01

    # EMA of model weights for self-play
    use_ema: bool = True
    # EMA decay is defined PER TRAINING STEP, while the meaningful quantity is a
    # window in ITERATIONS. A fixed 0.9999 gave a ~10-iteration window only at
    # ~1000 steps per iteration; at 40 steps the window stretched to 250
    # iterations, and self-play for 20 iterations in a row was played by an almost
    # initial network (measured on v7: at iter30 EMA had moved 7% of the way the
    # live weights had). 0 = derive from ema_window_iters and the step count; >0 = set explicitly.
    ema_decay: float = 0.0
    ema_window_iters: float = 10.0
    # EMA is not used for self-play before this iteration (early EMA = average
    # of near-random weights). It is updated throughout.
    ema_start_iter: int = 10
    force_save: bool = False  # if True — save checkpoint even at low loss

    # Fairy-Stockfish opponent. Empty path = pure self-play (FSF branches off).
    fsf_path: Optional[str] = None
    fsf_nodes: int = 500              # fixed node limit for FSF games
    fsf_mcts_sims: int = 100          # MCTS sims for our net when playing FSF
    fsf_skill: Optional[int] = None   # Fairy-Stockfish Skill Level (-20..20)
    fsf_elo: Optional[int] = None     # UCI_LimitStrength + UCI_Elo
    reset_ema: bool = False           # re-seed EMA from the live net on checkpoint load

    # Share of fsf_eval = -tanh(score_cp/400) (NN's POV, after the NN move) in
    # the value target; the rest is the game result.
    fsf_value_alpha: float = 0.7

    # Curriculum training: FSF skill changes while its node limit stays fixed.
    # None = random mover; integer values are Fairy-Stockfish Skill Level.
    curriculum_mode: bool = False
    fsf_nodes_current: int = 1        # legacy checkpoint field; not a strength ladder
    curriculum_nodes_min: int = 0     # legacy checkpoint field
    curriculum_nodes_max: int = 10000 # legacy checkpoint field
    curriculum_skill_current: Optional[int] = None
    curriculum_skill_min: int = -20
    curriculum_skill_max: int = 20
    curriculum_skill_step: int = 2
    curriculum_self_play_ratio: float = 0.0   # 0.0 = FSF only, 0.2 = 20% self-play
    curriculum_promote_threshold: float = 0.55  # avg winrate above → raise skill
    curriculum_demote_threshold: float = 0.35   # avg winrate below → lower skill
    curriculum_window: int = 3        # iterations for winrate averaging

    # Lagged opponent: play against an older snapshot, no external engine needed.
    # E.g. interval=5 saves a snapshot every 5 iterations; ratio=0.3 plays 30%
    # of the self-play games against a lagged snapshot.
    lag_opponent_interval: int = 0    # 0 = disabled
    lag_opponent_ratio: float = 0.0   # fraction of self-play vs lagged model
    lag_opponent_pool_size: int = 5   # how many snapshots to keep
    lag_opponent_sims: int = 50       # MCTS sims for lagged model

    # Softened FSF: probability of a random move instead of the engine's (0 = off)
    fsf_noise_prob: float = 0.0

    # On timeout (game reached max_game_length): True = draw, False = material evaluation
    timeout_as_draw: bool = False

    # Contempt: PUCT Q-bias on the network's draw probability. +N → avoid draws,
    # -N → accept them. Both sides apply it in self-play, so keep 0.0 there.
    contempt: float = 0.0

    def model_kwargs(self) -> dict:
        """Single source of truth for CapablancaNet construction."""
        return {
            "num_channels": self.num_channels,
            "num_res_blocks": self.num_res_blocks,
            "num_transformer_blocks": self.num_transformer_blocks,
            "transformer_heads": self.transformer_heads,
            "enable_mlh": self.enable_mlh,
            "enable_future": self.enable_future,
            "qkv_bias": self.qkv_bias,
            "use_rmsnorm": self.use_rmsnorm,
            "piece_embed_dim": self.piece_embed_dim,
            "qk_norm": self.qk_norm,
            "gated_attention": self.gated_attention,
            "swiglu": self.swiglu,
            "attn_policy": self.attn_policy,
            "smolgen_dim": self.smolgen_dim,
            "ffn_mult": self.ffn_mult,
            "restricted_policy": self.restricted_policy,
            "abs_pos_embed": self.abs_pos_embed,
            "wide_value": self.wide_value,
            "num_registers": self.num_registers,
            "value_residual": self.value_residual,
            "hyper_streams": self.hyper_streams,
            "dca_k": self.dca_k,
            "res_block_type": self.res_block_type,
            "global_pool_interval": self.global_pool_interval,
            "res_branch_zero_init": self.res_branch_zero_init,
            "smolgen_mode": self.smolgen_mode,
            "ray_scan": self.ray_scan,
            "attn_value_head": self.attn_value_head,
            "kv_heads": self.kv_heads,
            "ffn_mult_schedule": self.ffn_mult_schedule,
            "interleave_conv": self.interleave_conv,
            "loop_blocks": self.loop_blocks,
            "early_exit_layer": self.early_exit_layer,
            "enable_attack_head": self.enable_attack_head,
            "enable_hl_gauss_value": self.enable_hl_gauss_value,
            "enable_q_head": self.enable_q_head,
            "canon_layers": self.canon_layers,
            "enable_optimistic_policy": self.enable_optimistic_policy,
            "enable_value_error_head": self.enable_value_error_head,
            "enable_mtp": self.enable_mtp,
            "los_bias": self.los_bias,
        }

    def __post_init__(self):
        if self.res_block_type not in ("default", "bottleneck"):
            raise ValueError("res_block_type must be 'default' or 'bottleneck'")
        if self.global_pool_interval < 0:
            raise ValueError("global_pool_interval must be non-negative")
        if self.save_every <= 0:
            raise ValueError("save_every must be positive")
        if self.mcts_parallel_sims <= 0:
            raise ValueError("mcts_parallel_sims must be positive")
        if not 0 <= self.opening_plies <= 3:
            raise ValueError("opening_plies must be in [0, 3]: exhaustive opening trees grow exponentially")
        if self.num_transformer_blocks > 0 and self.num_channels % self.transformer_heads != 0:
            raise ValueError("num_channels must be divisible by transformer_heads")
        if self.dca_k < 0:
            raise ValueError("dca_k must be non-negative")
        if self.dca_k > 0 and self.num_transformer_blocks <= 0:
            raise ValueError("dca_k requires transformer blocks")
        if self.dca_k > 0 and (self.hyper_streams > 0 or self.value_residual):
            raise ValueError("dca_k is mutually exclusive with hyper_streams and value_residual")
        if self.attn_policy and self.restricted_policy:
            raise ValueError("attn_policy and restricted_policy are mutually exclusive")
        if not 0.0 <= self.dirichlet_eps <= 1.0:
            raise ValueError("dirichlet_eps must be in [0, 1]")
        if self.opponent_temperature <= 0.0:
            raise ValueError("opponent_temperature must be positive")
        if not 0.0 <= self.book_fraction <= 1.0:
            raise ValueError("book_fraction must be in [0, 1]")
        if self.fsf_skill is not None and not -20 <= self.fsf_skill <= 20:
            raise ValueError("fsf_skill must be in [-20, 20]")
        if self.fsf_skill is not None and self.fsf_elo is not None:
            raise ValueError("fsf_skill and fsf_elo are mutually exclusive")
        if self.curriculum_skill_step <= 0:
            raise ValueError("curriculum_skill_step must be positive")
        if not -20 <= self.curriculum_skill_min <= self.curriculum_skill_max <= 20:
            raise ValueError("curriculum skill range must lie within [-20, 20]")
        if (self.curriculum_skill_current is not None
                and not self.curriculum_skill_min <= self.curriculum_skill_current
                <= self.curriculum_skill_max):
            raise ValueError("curriculum_skill_current is outside the configured range")


def _make_mcts(net, cfg: Config, device: torch.device, batch_size: int,
               add_dirichlet: bool) -> UltraFastMCTS:
    """Build every game generator with the same search and inference settings."""
    return UltraFastMCTS(
        net, device, c_puct=cfg.c_puct, batch_size=batch_size,
        add_dirichlet=add_dirichlet, parallel_sims=cfg.mcts_parallel_sims,
        compile_mode=cfg.compile_inference,
        kld_threshold=cfg.kld_threshold if cfg.kld_enabled else 0.0,
        kld_check_every=cfg.kld_check_every,
        kld_min_sims_frac=cfg.kld_min_sims_frac,
        contempt=cfg.contempt,
        rep_search_perslot=cfg.rep_search_perslot,
        rust_c_puct=cfg.c_puct, trt_inference=cfg.trt_inference,
        cuda_engine=cfg.cuda_engine,
        rust_fpu=cfg.fpu, policy_temp=cfg.policy_temp,
        dirichlet_eps=cfg.dirichlet_eps,
        disable_early_stop=(cfg.policy_target_mode == "gumbel"),
        forced_playouts_k=cfg.forced_playouts_k,
        rust_eval_cache_size=cfg.rust_eval_cache,
        value_err_weight_power=cfg.value_err_weight_power,
        q_fpu_weight=cfg.q_fpu_weight,
    )


def _advance_curriculum_skill(cfg: Config, promote: bool) -> None:
    """Move Random ↔ Skill Level without using ineffective `go nodes 1` levels."""
    cur = cfg.curriculum_skill_current
    if promote:
        cfg.curriculum_skill_current = (
            cfg.curriculum_skill_min if cur is None else
            min(cfg.curriculum_skill_max, cur + cfg.curriculum_skill_step))
    elif cur is not None:
        cfg.curriculum_skill_current = (
            None if cur <= cfg.curriculum_skill_min else
            max(cfg.curriculum_skill_min, cur - cfg.curriculum_skill_step))


# (board, (pol_idx, pol_val), value, mlh_norm, future_idx, draw_target, legal_idx)
# mlh_norm = remaining_plies / MLH_PLY_NORM ∈ [0, 1]; 0.0 for old samples without MLH.
# draw_target = -1.0 → WDL reconstructed from value; ≥0 → full-WDL blend.
# legal_idx is sparse and empty for legacy samples.
CompactSample = Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray], float, float, int,
                      float, np.ndarray]
Sample = CompactSample
MLH_PLY_NORM = 200.0   # must match CapablancaNet.MLH_PLY_NORM


def pack_sample(board: np.ndarray, policy: np.ndarray, value: float,
                mlh_norm: float = 0.0, future_idx: int = -1,
                draw: float = -1.0, legal_idx=None) -> CompactSample:
    """future_idx: policy index of our move 2 half-moves ahead (-1 = unknown/none).
    draw: explicit WDL draw target ∈[0,1] for the full-WDL Q-blend; -1 = none
    (WDL reconstructed from value). legal_idx: all legal policy indices, if known."""
    board_f16 = board.astype(np.float16)
    nz = np.nonzero(policy)[0]
    pol_idx = nz.astype(np.int16)
    pol_val = policy[nz].astype(np.float16)
    if legal_idx is None:
        legal_idx = np.empty(0, dtype=np.int16)
    return (board_f16, (pol_idx, pol_val), np.float32(value),
            np.float32(mlh_norm), np.int32(future_idx), np.float32(draw),
            np.asarray(legal_idx, dtype=np.int16))


def pack_sample_sparse(board: np.ndarray, pol_sparse: Tuple[np.ndarray, np.ndarray],
                       value: float, mlh_norm: float = 0.0,
                       future_idx: int = -1, draw: float = -1.0,
                       legal_idx=None, pol_q=None) -> CompactSample:
    """Pack a sample when MCTS already returned sparse visit probabilities.
    draw: explicit WDL draw target ∈[0,1] (full-WDL Q-blend); -1 = none.
    pol_q: optional per-move Q(s,a) array aligned with pol_sparse[0] (NaN = missing)."""
    board_f16 = board.astype(np.float16)
    pol_idx, pol_val = pol_sparse
    if legal_idx is None:
        legal_idx = np.empty(0, dtype=np.int16)
    sample = (
        board_f16,
        (pol_idx.astype(np.int16, copy=False),
         pol_val.astype(np.float16, copy=False)),
        np.float32(value),
        np.float32(mlh_norm),
        np.int32(future_idx),
        np.float32(draw),
        np.asarray(legal_idx, dtype=np.int16),
    )
    if pol_q is not None:
        sample = sample + (np.asarray(pol_q, dtype=np.float16),)
    return sample


def unpack_policy(pol_sparse: Tuple[np.ndarray, np.ndarray],
                  size: int = 7000) -> np.ndarray:
    pol = np.zeros(size, dtype=np.float32)
    idx, val = pol_sparse
    pol[idx.astype(np.int32)] = val.astype(np.float32)
    return pol


def gumbel_improved_policy(idxs: np.ndarray, priors: np.ndarray,
                           visits: np.ndarray, qs: np.ndarray, root_v: float,
                           maxvisit_init: float = 50.0, value_scale: float = 0.1
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """Gumbel completed-Q improved policy target (Danihelka et al. 2022).

    Matches DeepMind mctx `qtransform_completed_by_mix_value`:
      completedQ(a) = Q(a) if N(a)>0 else v_mix
      v_mix = (v_root + ΣN · Σ_vis P·Q / Σ_vis P) / (1 + ΣN)
      normQ = (completedQ - lo) / (hi - lo)   # lo/hi over completedQ ∪ {v_mix}
      σ(a)  = (maxvisit_init + max_N) · value_scale · normQ
      π'(a) = softmax( log P(a) + σ(a) )

    The min-max normalize + value_scale=0.1 are essential: without them σ scales
    with the raw Q magnitude and saturates the target to one-hot. All inputs
    are side-to-move POV (Q = -child.q() from Rust, root_v from get_values).
    Falls back to the prior when there is no search signal. Returns (idxs, probs).
    """
    idxs = np.asarray(idxs, dtype=np.int64)
    priors = np.asarray(priors, dtype=np.float64)
    visits = np.asarray(visits, dtype=np.float64)
    qs = np.asarray(qs, dtype=np.float64)
    n = idxs.shape[0]
    sum_n = float(visits.sum())
    if n == 0 or sum_n <= 0.0:
        s = priors.sum()
        probs = (priors / s) if s > 0 else np.full(n, 1.0 / max(n, 1))
        return idxs, probs.astype(np.float32)

    vis_mask = visits > 0
    sum_pi_vis = float(priors[vis_mask].sum())
    if sum_pi_vis > 1e-9:
        weighted_q = float((priors[vis_mask] * qs[vis_mask]).sum()) / sum_pi_vis
    else:
        weighted_q = float(root_v)
    v_mix = (float(root_v) + sum_n * weighted_q) / (1.0 + sum_n)

    completed_q = np.where(vis_mask, qs, v_mix)
    # Min-max rescale to [0,1], range taken over completedQ and v_mix (mctx).
    lo = min(v_mix, float(completed_q.min()))
    hi = max(v_mix, float(completed_q.max()))
    norm_q = (completed_q - lo) / max(hi - lo, 1e-8)

    max_n = float(visits.max())
    sigma = (maxvisit_init + max_n) * value_scale * norm_q
    logits = np.log(np.maximum(priors, 1e-9)) + sigma
    logits -= logits.max()  # softmax stabilization
    e = np.exp(logits)
    probs = e / e.sum()
    return idxs, probs.astype(np.float32)


# ── Optimizer ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def _newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the orthogonal factor of G (Muon, Jordan et al. 2024).

    Quintic Newton-Schulz on the normalised matrix. The reference coefficients
    do not converge to an exact orthogonalisation; they push the singular values
    into a band around 1, which is all the update needs. Runs in bfloat16 to
    keep the per-step overhead low.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Momentum-orthogonalised SGD for 2D weight matrices.

    The momentum is replaced by its orthogonal factor before stepping, which
    equalises its singular values. Only for matrix-shaped parameters; norms,
    biases and 1D/4D tensors belong in AdamW (`build_optimizer` splits them).

    lr is not comparable to AdamW's: the update is unit-scale, so use ~1e-2
    where AdamW uses ~1e-3.
    """

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True,
                 ns_steps=5, weight_decay=0.0):
        super().__init__(list(params), dict(lr=lr, momentum=momentum,
                                            nesterov=nesterov, ns_steps=ns_steps,
                                            weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            mom, nesterov = group["momentum"], group["nesterov"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(g)
                buf = st["momentum_buffer"]
                buf.lerp_(g, 1.0 - mom)
                upd = g.lerp_(buf, mom) if nesterov else buf
                upd = _newton_schulz_orthogonalize(upd, group["ns_steps"])
                # Scale by the aspect ratio so wide and tall matrices move by a
                # comparable amount (reference implementation's rule).
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if group["weight_decay"] > 0.0:
                    p.mul_(1.0 - group["lr"] * group["weight_decay"])
                p.add_(upd, alpha=-group["lr"] * scale)
        return loss


class _MultiOptimizer:
    """Two optimizers behind one optimizer-shaped surface.

    `param_groups` is the concatenation, so the LR scheduler works unchanged:
    it records each group's own `base_lr`, so Muon's larger LR is annealed on
    the same cosine without being overwritten by AdamW's.
    """

    def __init__(self, *opts):
        self.opts = [o for o in opts if o is not None]

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def zero_grad(self, set_to_none: bool = True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.opts:
            o.step()

    def state_dict(self):
        return {"multi": [o.state_dict() for o in self.opts]}

    def load_state_dict(self, sd):
        if "multi" not in sd:
            raise ValueError("checkpoint holds a single-optimizer state")
        for o, s in zip(self.opts, sd["multi"]):
            o.load_state_dict(s)


def build_optimizer(net, cfg, device):
    """AdamW, or Muon on the 2D weights + AdamW on everything else."""
    fused = (device.type == "cuda")   # fused AdamW is CUDA-only
    if cfg.optimizer != "muon":
        return torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate,
                                 weight_decay=cfg.weight_decay, fused=fused)
    matrices, others = [], []
    linear_weight_ids = {
        id(module.weight) for module in net.modules()
        if isinstance(module, nn.Linear)
    }
    for _, p in net.named_parameters():
        if not p.requires_grad:
            continue
        # Role, not just rank: RPB bias tables and HyperConnection mixing logits
        # are also 2D, but orthogonalising their updates is semantically wrong.
        (matrices if id(p) in linear_weight_ids and min(p.shape) > 1 else others).append(p)
    adamw = torch.optim.AdamW(others, lr=cfg.learning_rate,
                              weight_decay=cfg.weight_decay, fused=fused)
    muon = Muon(matrices, lr=cfg.muon_lr, weight_decay=cfg.weight_decay)
    print(f"   Оптимайзер:    Muon на {len(matrices)} матрицах "
          f"({sum(p.numel() for p in matrices)/1e6:.1f}M) + AdamW на "
          f"{len(others)} прочих ({sum(p.numel() for p in others)/1e6:.1f}M)")
    return _MultiOptimizer(adamw, muon)


# ── Replay Buffer ─────────────────────────────────────────────────────────────

class _RowsView:
    """The old `buffer.data` interface: a sequence of CompactSample tuples
    assembled from the arrays on request. Indices are physical ring rows."""

    def __init__(self, buf):
        self._buf = buf

    def __len__(self):
        return self._buf._n

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._buf.row(j) for j in range(*i.indices(self._buf._n))]
        i = int(i)
        if i < 0:
            i += self._buf._n
        if not 0 <= i < self._buf._n:
            raise IndexError(i)
        return self._buf.row(i)

    def __iter__(self):
        return (self._buf.row(j) for j in range(self._buf._n))

    def __reduce__(self):
        return (list, (list(self),))


def build_flip_policy_idx() -> np.ndarray:
    """Maps canonical opponent-frame policy indices to our board orientation."""
    out = np.arange(7000, dtype=np.int64)
    idx = np.arange(6400, dtype=np.int64)
    f = idx // 80
    t = idx % 80
    flip_f = (7 - f // 10) * 10 + (f % 10)
    flip_t = (7 - t // 10) * 10 + (t % 10)
    out[:6400] = flip_f * 80 + flip_t
    return out


_FLIP_POLICY_IDX = build_flip_policy_idx()


class ReplayBuffer:
    """A ring of positions in preallocated arrays instead of a list of tuples.

    Boards are stored as bits: every encoder plane except halfmove/100 is
    binary, and 1M positions take 1.5 GB instead of 22 GB. Rows where
    a binary plane is not 0/1 after all (or is -0.0) live whole in _raw_boards,
    so storage is lossless for any board of the same length. The batch is assembled
    vectorized and unpacked already on the GPU (collate_indices)."""

    _HM_PLANE = CapablancaNet.HISTORY_LEN * CapablancaNet.PLANES_PER_BOARD + 1
    _SQ = CapablancaNet.BOARD_H * CapablancaNet.BOARD_W
    BOARD_LEN = CapablancaNet.INPUT_PLANES * _SQ
    _HM0, _HM1 = _HM_PLANE * _SQ, (_HM_PLANE + 1) * _SQ
    _NBITS = BOARD_LEN - _SQ
    _NBYTES = (_NBITS + 7) // 8
    _F16_ONE = np.float16(1.0).view(np.uint16)

    def __init__(self, max_size: int):
        self.max_size = max_size
        # np.zeros does not touch pages: an empty 1M buffer costs no memory.
        self._bits = np.zeros((max_size, self._NBYTES), dtype=np.uint8)
        self._hm = np.zeros((max_size, self._SQ), dtype=np.float16)
        self._raw_boards = {}
        self._pol_k = 0
        self._pol_idx = np.zeros((max_size, 0), dtype=np.int16)
        self._pol_val = np.zeros((max_size, 0), dtype=np.float16)
        self._pol_q = None  # lazily allocated float16 (max_size, _pol_k) when q_head data arrives
        self._pol_n = np.zeros(max_size, dtype=np.int32)
        self._legal_k = 0
        self._legal_idx = np.zeros((max_size, 0), dtype=np.int16)
        self._legal_n = np.zeros(max_size, dtype=np.int32)
        # float64: the WDL target is computed in double from what sat in the tuple,
        # and that can be a python float — rounding to f32 here would give a different batch.
        self._value = np.zeros(max_size, dtype=np.float64)
        self._mlh = np.zeros(max_size, dtype=np.float64)
        self._future = np.zeros(max_size, dtype=np.int64)
        self._draw = np.zeros(max_size, dtype=np.float64)
        self._board_shape = (self.BOARD_LEN,)
        self._n = 0
        self._trimmed = False
        # float32 copy of value for fast W/D/L stratification.
        self._val_arr = np.zeros(max_size, dtype=np.float32)
        # How many times the row was drawn into a batch. Counted from process start:
        # rows loaded from disk start at zero, so until the buffer wraps the number is understated.
        self._draws = np.zeros(max_size, dtype=np.uint32)
        self._ptr = 0
        self._full = False
        self._val_bins_cache = None
        self._blunder_probs_cache = None

    # ── storage ──────────────────────────────────────────────────────────────

    def _grow_policy(self, k: int):
        if k <= self._pol_k:
            return
        k = max(64, -(-k // 32) * 32)
        idx = np.zeros((self.max_size, k), dtype=np.int16)
        val = np.zeros((self.max_size, k), dtype=np.float16)
        if self._pol_k:
            idx[:self._n, :self._pol_k] = self._pol_idx[:self._n]
            val[:self._n, :self._pol_k] = self._pol_val[:self._n]
        if self._pol_q is not None:
            q_arr = np.full((self.max_size, k), np.nan, dtype=np.float16)
            if self._pol_k:
                q_arr[:self._n, :self._pol_k] = self._pol_q[:self._n]
            self._pol_q = q_arr
        self._pol_idx, self._pol_val, self._pol_k = idx, val, k

    def _grow_legal(self, k: int):
        if k <= self._legal_k:
            return
        k = max(64, -(-k // 32) * 32)
        idx = np.full((self.max_size, k), -1, dtype=np.int16)
        if self._legal_k:
            idx[:self._n, :self._legal_k] = self._legal_idx[:self._n]
        self._legal_idx, self._legal_k = idx, k

    def _store(self, rows, boards, pol_idx, pol_val, pol_n, value, mlh, future, draw,
               legal_idx, legal_n, pol_q=None):
        """Write rows into physical positions `rows` (no duplicates).
        boards: (m, BOARD_LEN) float16; pol_*: (m, k) with padding, pol_n — the lengths."""
        b = np.ascontiguousarray(boards, dtype=np.float16).reshape(len(rows), -1)
        if b.shape[1] != self.BOARD_LEN:
            raise ValueError(f"доска {b.shape[1]} элементов, ожидалось {self.BOARD_LEN}")
        u = b.view(np.uint16)
        binary = np.concatenate([u[:, :self._HM0], u[:, self._HM1:]], axis=1)
        ok = ((binary == 0) | (binary == self._F16_ONE)).all(axis=1)
        self._bits[rows] = np.packbits(binary != 0, axis=1)
        self._hm[rows] = b[:, self._HM0:self._HM1]
        if self._raw_boards:
            for r in rows:
                self._raw_boards.pop(int(r), None)
        for j in np.flatnonzero(~ok):
            self._raw_boards[int(rows[j])] = b[j].copy()
        self._grow_policy(pol_idx.shape[1])
        k = pol_idx.shape[1]
        self._pol_idx[rows] = 0
        self._pol_val[rows] = 0
        self._pol_idx[rows, :k] = pol_idx
        self._pol_val[rows, :k] = pol_val
        if pol_q is not None:
            if self._pol_q is None:
                self._pol_q = np.full((self.max_size, self._pol_k), np.nan, dtype=np.float16)
            self._pol_q[rows] = np.nan
            self._pol_q[rows, :pol_q.shape[1]] = pol_q
        elif self._pol_q is not None:
            self._pol_q[rows] = np.nan
        self._pol_n[rows] = pol_n
        self._grow_legal(legal_idx.shape[1])
        lk = legal_idx.shape[1]
        self._legal_idx[rows] = -1
        self._legal_idx[rows, :lk] = legal_idx
        self._legal_n[rows] = legal_n
        self._value[rows] = value
        self._mlh[rows] = mlh
        self._future[rows] = future
        self._draw[rows] = draw
        self._val_arr[rows] = value
        self._draws[rows] = 0
        self._val_bins_cache = None
        self._blunder_probs_cache = None

    def _next_rows(self, m: int) -> np.ndarray:
        """The same physical positions the old buffer's per-item push would give."""
        rows = np.empty(m, dtype=np.int64)
        for j in range(m):
            self._ptr = self._ptr % self.max_size
            if not self._full:
                rows[j] = self._n
                self._n += 1
                if self._n == self.max_size:
                    self._full = True
            else:
                rows[j] = self._ptr
            self._ptr = (self._ptr + 1) % self.max_size
        return rows

    def _push_block(self, boards, pol_idx, pol_val, pol_n, value, mlh, future, draw,
                    legal_idx, legal_n, pol_q=None):
        m = len(value)
        if m == 0:
            return
        rows = self._next_rows(m)
        # The ring is shorter than a block: the last of the rows goes into the physical slot.
        _, last = np.unique(rows[::-1], return_index=True)
        keep = np.sort(m - 1 - last)
        if len(keep) < m:
            rows = rows[keep]
            boards, pol_idx, pol_val = boards[keep], pol_idx[keep], pol_val[keep]
            pol_n, value, mlh = pol_n[keep], value[keep], mlh[keep]
            future, draw = future[keep], draw[keep]
            legal_idx, legal_n = legal_idx[keep], legal_n[keep]
            if pol_q is not None:
                pol_q = pol_q[keep]
        self._store(rows, boards, pol_idx, pol_val, pol_n, value, mlh, future, draw,
                    legal_idx, legal_n, pol_q=pol_q)

    @staticmethod
    def _samples_to_arrays(samples):
        m = len(samples)
        k = max((len(s[1][0]) for s in samples), default=0)
        boards = np.stack([np.asarray(s[0], dtype=np.float16).reshape(-1) for s in samples])
        pol_idx = np.zeros((m, k), dtype=np.int16)
        pol_val = np.zeros((m, k), dtype=np.float16)
        pol_n = np.zeros(m, dtype=np.int32)
        for j, s in enumerate(samples):
            idx, val = s[1]
            kk = len(idx)
            pol_n[j] = kk
            if kk:
                pol_idx[j, :kk] = idx
                pol_val[j, :kk] = val
        value = np.array([float(s[2]) for s in samples], dtype=np.float64)
        mlh = np.array([float(s[3]) if len(s) > 3 else 0.0 for s in samples],
                       dtype=np.float64)
        future = np.array([int(s[4]) if len(s) > 4 else -1 for s in samples],
                          dtype=np.int64)
        draw = np.array([float(s[5]) if len(s) > 5 else -1.0 for s in samples],
                        dtype=np.float64)
        legal_width = max((len(s[6]) if len(s) > 6 else 0 for s in samples), default=0)
        legal_idx = np.full((m, legal_width), -1, dtype=np.int16)
        legal_n = np.zeros(m, dtype=np.int32)
        for j, s in enumerate(samples):
            legal = np.asarray(s[6] if len(s) > 6 else [], dtype=np.int16)
            legal_n[j] = len(legal)
            if len(legal):
                legal_idx[j, :len(legal)] = legal
        has_q = any(len(s) > 7 and s[7] is not None for s in samples)
        pol_q = np.full((m, k), np.nan, dtype=np.float16) if has_q else None
        if pol_q is not None:
            for j, s in enumerate(samples):
                if len(s) > 7 and s[7] is not None:
                    qv = np.asarray(s[7], dtype=np.float16)
                    kk = min(len(qv), k)
                    if kk:
                        pol_q[j, :kk] = qv[:kk]
        return (boards, pol_idx, pol_val, pol_n, value, mlh, future, draw,
                legal_idx, legal_n, pol_q)

    def push(self, samples: List[Sample]):
        if samples and self._board_shape == (self.BOARD_LEN,):
            self._board_shape = tuple(np.shape(samples[0][0]))
        for a in range(0, len(samples), 4096):
            self._push_block(*self._samples_to_arrays(samples[a:a + 4096]))

    def push_arrays(self, a: dict):
        """Rows of the buffer_io archive (read_archive) — without tuples in the middle."""
        boards = a["boards"]
        n = boards.shape[0]
        if n == 0:
            return
        self._board_shape = tuple(boards.shape[1:])
        draws = a.get("draws")
        legal_all = a.get("legal_idx")
        pol_q_all = a.get("pol_q")
        for s in range(0, n, 4096):
            e = min(n, s + 4096)
            pi = a["pol_idx"][s:e]
            pq_slice = (np.where(pi >= 0, pol_q_all[s:e], np.nan).astype(np.float16)
                        if pol_q_all is not None else None)
            self._push_block(
                boards[s:e].reshape(e - s, -1),
                np.where(pi >= 0, pi, 0).astype(np.int16),
                np.where(pi >= 0, a["pol_val"][s:e], 0).astype(np.float16),
                (pi >= 0).sum(axis=1).astype(np.int32),
                a["values"][s:e].astype(np.float64),
                a["mlhs"][s:e].astype(np.float64),
                a["futures"][s:e].astype(np.int64),
                (draws[s:e].astype(np.float64) if draws is not None
                 else np.full(e - s, -1.0)),
                (np.where(legal_all[s:e] >= 0, legal_all[s:e], 0).astype(np.int16)
                 if legal_all is not None else np.full((e - s, 0), -1, dtype=np.int16)),
                ((legal_all[s:e] >= 0).sum(axis=1).astype(np.int32)
                 if legal_all is not None else np.zeros(e - s, dtype=np.int32)),
                pol_q=pq_slice)

    def _board_rows(self, rows) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        bits = np.unpackbits(self._bits[rows], axis=1, count=self._NBITS)
        out = np.empty((len(rows), self.BOARD_LEN), dtype=np.float16)
        out[:, :self._HM0] = bits[:, :self._HM0]
        out[:, self._HM0:self._HM1] = self._hm[rows]
        out[:, self._HM1:] = bits[:, self._HM0:]
        if self._raw_boards:
            for j, r in enumerate(rows):
                raw = self._raw_boards.get(int(r))
                if raw is not None:
                    out[j] = raw
        return out

    def row(self, i: int) -> Sample:
        k = int(self._pol_n[i])
        lk = int(self._legal_n[i])
        legal = self._legal_idx[i, :lk].copy() if lk else np.empty(0, dtype=np.int16)
        return (self._board_rows([i])[0].reshape(self._board_shape),
                (self._pol_idx[i, :k].copy(), self._pol_val[i, :k].copy()),
                float(self._value[i]),
                float(self._mlh[i]), int(self._future[i]), float(self._draw[i]),
                legal)

    @property
    def data(self):
        return _RowsView(self)

    @data.setter
    def data(self, samples):
        """Old (pickle) paths assign the list whole: row i is position i."""
        samples = list(samples)
        self._trimmed = len(samples) > self.max_size
        if self._trimmed:
            samples = samples[-self.max_size:]
        self._n = 0
        self._raw_boards = {}
        self._full = False
        self._ptr = 0
        self._val_bins_cache = None
        self._blunder_probs_cache = None
        self.push(samples)

    def rebuild_val_arr(self):
        """Compatibility with the old interface: _val_arr is maintained on write.
        Only the unrolling after assigning data longer than the ring is left."""
        if self._trimmed:
            self._ptr = 0
            self._full = True
            self._trimmed = False
        self._val_bins_cache = None
        self._blunder_probs_cache = None

    def save_npz(self, path: str):
        """Whole buffer as one archive, ring in physical order with meta
        [ptr, full]. Training writes per-iteration chunks instead (see
        buffer_io); this stays for tools and one-off exports."""
        buffer_io.write_samples(path, self.data, [self._ptr, int(self._full)])

    def load_npz(self, path: str):
        a = buffer_io.read_archive(path)
        saved_ptr, saved_full = int(a["meta"][0]), bool(a["meta"][1])
        n = a["boards"].shape[0]
        # The file stores the ring in physical order: in a full buffer the oldest
        # position sits at the saved ptr. We unroll into age order and decide whether
        # the buffer is full from the CURRENT max_size, not from the flag in the file
        # (otherwise a resume with a larger --buffer-max did not grow but kept
        # overwriting the old data in a ring).
        order = np.arange(n)
        if saved_full and n:
            k = saved_ptr % n
            order = np.concatenate([order[k:], order[:k]])
        if n > self.max_size:
            order = order[-self.max_size:]
        self._n, self._ptr, self._full, self._raw_boards = 0, 0, False, {}
        self._val_bins_cache = None
        self._blunder_probs_cache = None
        rows = {f: a[f][order] for f in buffer_io._ROWS if f in a}
        self.push_arrays(rows)
        self._full = self._n >= self.max_size
        self._ptr = self._n % self.max_size

    def load_chunks(self, d: str):
        """Push every chunk oldest first; the ring keeps the newest max_size."""
        for _, path in buffer_io.list_chunks(d):
            self.push_arrays(buffer_io.read_archive(path))
        self._blunder_probs_cache = None

    # ── sampling ─────────────────────────────────────────────────────────────

    def sample_indices(self, batch_size: int) -> np.ndarray:
        n = self._n
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        indices = np.random.choice(n, batch_size, replace=True)
        np.add.at(self._draws, indices, 1)
        return indices

    def sample_blunder_indices(self, batch_size: int, alpha: float = 0.5) -> np.ndarray:
        """Mix uniform sampling with weights proportional to consecutive-ply value jumps."""
        n = self._n
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        if alpha <= 0.0 or n < 2:
            return self.sample_indices(batch_size)
        if self._blunder_probs_cache is None or self._blunder_probs_cache[0] != alpha:
            mlh = self._mlh[:n]
            val = self._value[:n]
            same = mlh[:-1] > mlh[1:]
            if self._full and 0 < self._ptr < n:
                same[self._ptr - 1] = False
            jump = np.zeros(n, dtype=np.float64)
            jump[:-1] = np.where(same, np.abs(val[:-1] + val[1:]), 0.0)
            w = jump + 0.05
            w_sum = float(w.sum())
            p_sharp = w / w_sum if w_sum > 0.0 else np.full(n, 1.0 / n)
            probs = (1.0 - alpha) / n + alpha * p_sharp
            probs /= probs.sum()
            self._blunder_probs_cache = (alpha, probs)
        indices = np.random.choice(n, batch_size, replace=True, p=self._blunder_probs_cache[1])
        np.add.at(self._draws, indices, 1)
        return indices

    def sample(self, batch_size: int) -> List[Sample]:
        return [self.row(i) for i in self.sample_indices(batch_size)]

    def draw_stats(self):
        """(average over the buffer, average over the oldest 5%). The oldest are the rows
        on their way out of the buffer; their number is exactly the passes a position lives through."""
        n = self._n
        if n == 0:
            return 0.0, 0.0
        k = max(1, n // 20)
        if self._full:
            idx = (self._ptr + np.arange(k)) % self.max_size
        else:
            idx = np.arange(k)
        return float(self._draws[:n].mean()), float(self._draws[idx].mean())

    def sample_balanced_indices(self, batch_size: int) -> np.ndarray:
        """Sample with win/draw/loss balancing (approximately 33/33/33).

        If one class is missing — balances over available classes.
        Bins by value: win > 0.15, loss < -0.15, draw between. If a bin is small
        its duplicates are capped (each element at most ~3 times per batch); with
        fewer than 2 classes or a bin under 50 rows it falls back to plain sampling.
        Draws from np.random in exactly the order the list-based version did.
        """
        n = self._n
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        if self._val_bins_cache is None:
            vals = self._val_arr[:n]
            self._val_bins_cache = (
                np.where(vals > 0.15)[0],
                np.where((vals >= -0.15) & (vals <= 0.15))[0],
                np.where(vals < -0.15)[0],
            )
        win_idx, draw_idx, loss_idx = self._val_bins_cache

        bins = [b for b in [win_idx, draw_idx, loss_idx] if len(b) > 0]
        if len(bins) < 2:
            return self.sample_indices(batch_size)

        # Smallest bin too small: balancing is useless
        min_bin = min(len(b) for b in bins)
        if min_bin < 50:
            return self.sample_indices(batch_size)

        per_bin = batch_size // len(bins)
        result = []
        for b in bins:
            take = min(per_bin, len(b) * 3)
            local_idx = np.random.randint(0, len(b), take)
            result.extend(int(b[i]) for i in local_idx)
        # Top up from the largest bin (usually draw) after capping
        big_bin = max(bins, key=len)
        while len(result) < batch_size:
            result.append(int(big_bin[np.random.randint(len(big_bin))]))
        # A list, not an array: np.random.shuffle spends randomness the same way,
        # but this way the order is guaranteed to match the old tuple sampling.
        np.random.shuffle(result)
        out = np.asarray(result[:batch_size], dtype=np.int64)
        np.add.at(self._draws, out, 1)
        return out

    def sample_balanced(self, batch_size: int) -> List[Sample]:
        return [self.row(i) for i in self.sample_balanced_indices(batch_size)]

    def collate_indices(self, indices, device):
        """Batch by physical rows — the same tensors as _collate_batch over the tuples
        of those rows, but board bits and the sparse policy travel to the GPU as they are
        (~0.9 MB instead of ~37 MB) and are unpacked there."""
        idx = np.asarray(indices, dtype=np.int64)
        B = len(idx)
        dev = torch.device(device)
        bits = torch.from_numpy(self._bits[idx]).to(dev, non_blocking=True)
        hm = torch.from_numpy(self._hm[idx]).to(dev, non_blocking=True)
        k = int(self._pol_n[idx].max()) if B else 0
        pol_idx = torch.from_numpy(self._pol_idx[idx, :k]).to(dev, non_blocking=True).long()
        pol_val = torch.from_numpy(self._pol_val[idx, :k]).to(dev, non_blocking=True)

        shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
        planes = ((bits.unsqueeze(-1) >> shifts) & 1).reshape(B, -1)[:, :self._NBITS]
        planes = planes.to(torch.float32)
        boards = torch.cat([planes[:, :self._HM0], hm.to(torch.float32),
                            planes[:, self._HM0:]], dim=1)
        raw = [(j, self._raw_boards[int(r)]) for j, r in enumerate(idx)
               if int(r) in self._raw_boards] if self._raw_boards else []
        if raw:
            rj = torch.as_tensor([j for j, _ in raw], device=dev)
            boards[rj] = torch.from_numpy(np.stack([b for _, b in raw])).to(dev).float()
        boards = boards.reshape(B, CapablancaNet.INPUT_PLANES,
                                CapablancaNet.BOARD_H, CapablancaNet.BOARD_W)

        # The padding goes to index 0 with a zero: scatter_add adds 0.0 and
        # cannot overwrite a real value in the same cell.
        policies = torch.zeros(B, 7000, dtype=torch.float32, device=dev)
        if k:
            policies.scatter_add_(1, pol_idx, pol_val.to(torch.float32))

        legal_width = int(self._legal_n[idx].max()) if B else 0
        legal_mask = torch.ones(B, 7000, dtype=torch.bool, device=dev)
        if legal_width:
            legal_idx_t = torch.from_numpy(
                self._legal_idx[idx, :legal_width]).to(dev, non_blocking=True).long()
            masked_rows = torch.from_numpy(
                np.flatnonzero(self._legal_n[idx] > 0)).to(dev)
            legal_mask[masked_rows] = False
            valid = legal_idx_t >= 0
            row_ids = torch.arange(B, device=dev).unsqueeze(1).expand_as(legal_idx_t)
            legal_mask[row_ids[valid], legal_idx_t[valid]] = True

        # value_draw_to_wdl / value_to_wdl over all rows at once, in double.
        v = np.clip(self._value[idx], -1.0, 1.0)
        d = self._draw[idx]
        has_d = ~(d < 0.0)
        dc = np.clip(d, 0.0, 1.0)
        pos = lambda x: np.where(x > 0.0, x, 0.0)
        w1, l1, d1 = pos((1.0 - dc + v) / 2.0), pos((1.0 - dc - v) / 2.0), pos(dc)
        s = w1 + d1 + l1
        tiny = s <= 1e-8
        s_safe = np.where(tiny, 1.0, s)
        wdl_d = np.stack([w1 / s_safe, d1 / s_safe, l1 / s_safe], axis=1)
        wdl_d[tiny] = (0.0, 1.0, 0.0)
        wdl_v = np.stack([pos(v), pos(1.0 - np.abs(v)), pos(-v)], axis=1)
        wdl = np.where(has_d[:, None], wdl_d, wdl_v).astype(np.float32)

        return (
            boards,
            policies,
            torch.from_numpy(wdl).to(dev, non_blocking=True),
            torch.from_numpy(self._mlh[idx].astype(np.float32)).to(dev, non_blocking=True),
            torch.from_numpy(self._future[idx]).to(dev, non_blocking=True),
            legal_mask,
        )

    def collate_q_targets(self, indices, device):
        """Returns dense (q_tgt, q_mask) of shape (B, 7000) for visited moves with Q(s,a)."""
        if self._pol_q is None:
            return None, None
        idx = np.asarray(indices, dtype=np.int64)
        B = len(idx)
        k = int(self._pol_n[idx].max()) if B else 0
        if B == 0 or k == 0:
            return None, None
        dev = torch.device(device)
        p_idx = torch.from_numpy(self._pol_idx[idx, :k]).to(dev, non_blocking=True).long()
        p_q = torch.from_numpy(self._pol_q[idx, :k]).to(dev, non_blocking=True).float()
        finite = torch.isfinite(p_q)
        if not finite.any():
            return None, None
        q_tgt = torch.zeros(B, 7000, dtype=torch.float32, device=dev)
        q_mask = torch.zeros(B, 7000, dtype=torch.bool, device=dev)
        row_ids = torch.arange(B, device=dev).unsqueeze(1).expand_as(p_idx)
        r_f = row_ids[finite]
        c_f = p_idx[finite]
        q_tgt[r_f, c_f] = p_q[finite].clamp(-1.0, 1.0)
        q_mask[r_f, c_f] = True
        return q_tgt, q_mask

    def collate_mtp_targets(self, indices, device):
        """Returns 3-ply sequential targets: (reply_pol, reply_mask, follow_pol, follow_mask)."""
        idx = np.asarray(indices, dtype=np.int64)
        B = len(idx)
        n = self._n
        dev = torch.device(device)
        reply_pol = torch.zeros(B, 7000, dtype=torch.float32, device=dev)
        follow_pol = torch.zeros(B, 7000, dtype=torch.float32, device=dev)
        reply_mask = torch.zeros(B, dtype=torch.bool, device=dev)
        follow_mask = torch.zeros(B, dtype=torch.bool, device=dev)
        if B == 0 or n < 2:
            return reply_pol, reply_mask, follow_pol, follow_mask

        wrap_i = (self._ptr - 1) if (self._full and 0 < self._ptr < n) else -1
        j_arr = idx + 1
        j_in = j_arr < n
        j_safe = np.where(j_in, j_arr, 0)
        valid_1 = j_in & (idx != wrap_i) & (self._mlh[idx] > self._mlh[j_safe])

        k_arr = idx + 2
        k_in = k_arr < n
        k_safe = np.where(k_in, k_arr, 0)
        valid_2 = valid_1 & k_in & (j_arr != wrap_i) & (self._mlh[j_safe] > self._mlh[k_safe])

        r1 = np.flatnonzero(valid_1)
        if len(r1):
            j_rows = j_arr[r1]
            k1 = int(self._pol_n[j_rows].max())
            if k1 > 0:
                p_idx = torch.from_numpy(_FLIP_POLICY_IDX[self._pol_idx[j_rows, :k1]]).to(
                    dev, non_blocking=True).long()
                p_val = torch.from_numpy(self._pol_val[j_rows, :k1]).to(
                    dev, non_blocking=True).float()
                sub = torch.zeros(len(r1), 7000, dtype=torch.float32, device=dev)
                sub.scatter_add_(1, p_idx, p_val)
                r1_t = torch.from_numpy(r1).to(dev)
                reply_pol[r1_t] = sub
                s1 = reply_pol.sum(dim=1)
                reply_mask = s1 > 1e-6
                if reply_mask.any():
                    reply_pol[reply_mask] = reply_pol[reply_mask] / s1[reply_mask].unsqueeze(1)

        r2 = np.flatnonzero(valid_2)
        if len(r2):
            k_rows = k_arr[r2]
            k2 = int(self._pol_n[k_rows].max())
            if k2 > 0:
                p_idx = torch.from_numpy(self._pol_idx[k_rows, :k2]).to(
                    dev, non_blocking=True).long()
                p_val = torch.from_numpy(self._pol_val[k_rows, :k2]).to(
                    dev, non_blocking=True).float()
                sub = torch.zeros(len(r2), 7000, dtype=torch.float32, device=dev)
                sub.scatter_add_(1, p_idx, p_val)
                r2_t = torch.from_numpy(r2).to(dev)
                follow_pol[r2_t] = sub
                s2 = follow_pol.sum(dim=1)
                follow_mask = (s2 > 1e-6) & reply_mask
                if follow_mask.any():
                    follow_pol[follow_mask] = follow_pol[follow_mask] / s2[follow_mask].unsqueeze(1)

        return reply_pol, reply_mask, follow_pol, follow_mask

    def __len__(self):
        return self._n


# ── Policy diversity diagnostics ──────────────────────────────────────────────

def policy_diversity_stats(samples: List[Sample], n: int = 200) -> dict:
    """
    Diversity metrics over a random sample.
    entropy_mean  — mean policy entropy (normal ~1.5-4.0, collapse < 0.3)
    top1_mean     — mean probability of best move (collapse > 0.95)
    nonzero_mean  — mean number of non-zero moves
    value_std / value_mean — std (collapse < 0.05) and mean of value
    """
    if not samples:
        return {}
    idx = np.random.choice(len(samples), min(n, len(samples)), replace=False)
    entropies, top1s, nonzeros, values = [], [], [], []
    for i in idx:
        pol = unpack_policy(samples[i][1])
        pol_nz = pol[pol > 0]
        if len(pol_nz) > 0:
            ent = float(-np.sum(pol_nz * np.log(pol_nz + 1e-12)))
            entropies.append(ent)
            top1s.append(float(pol_nz.max()))
            nonzeros.append(len(pol_nz))
        values.append(float(samples[i][2]))
    return {
        "entropy_mean": float(np.mean(entropies)) if entropies else 0.0,
        "top1_mean":    float(np.mean(top1s))     if top1s    else 0.0,
        "nonzero_mean": float(np.mean(nonzeros))  if nonzeros else 0.0,
        "value_std":    float(np.std(values))     if values   else 0.0,
        "value_mean":   float(np.mean(values))    if values   else 0.0,
    }


def print_diversity(stats: dict, prefix: str = "  Diversity"):
    if not stats:
        return
    warn = ""
    if stats.get("value_std", 1.0) < 0.05:
        warn += " ⚠️ value_std критически мало!"
    if stats.get("entropy_mean", 1.0) < 0.3:
        warn += " ⚠️ entropy критически мала!"
    if stats.get("top1_mean", 0.0) > 0.95:
        warn += " ⚠️ top1 почти 1 — policy схлопнулась!"
    print(f"{prefix}: entropy={stats['entropy_mean']:.3f}  "
          f"top1={stats['top1_mean']:.3f}  "
          f"nonzero={stats['nonzero_mean']:.1f}  "
          f"value_std={stats['value_std']:.3f}  "
          f"value_mean={stats['value_mean']:.3f}{warn}")


# ── Self-play ─────────────────────────────────────────────────────────────────

# Games taken off a batch at the length threshold and waiting to be finished. They
# live between iterations: the slot is freed at once, and the game is finished
# where room is found. The content is the slot state, see _park below.
_PARKED_GAMES: deque = deque()
_OPENING_LINES_CACHE: Dict[int, list] = {}


def _get_opening_lines(plies: int) -> list:
    """Enumerate unique positions at `plies` half-moves, cached across iterations."""
    if plies <= 0:
        return []
    cached = _OPENING_LINES_CACHE.get(plies)
    if cached is not None:
        return cached
    lvl = [(CapablancaEngine(), [])]
    for _ in range(plies):
        nxt = []
        seen = set()
        for eng, seq in lvl:
            for m in eng.get_legal_moves_int():
                child = eng.copy()
                child.make_move_int(m)
                h = child.position_hash()
                if h not in seen:
                    seen.add(h)
                    nxt.append((child, seq + [m]))
        lvl = nxt
    lines = [seq for _, seq in lvl]
    _OPENING_LINES_CACHE[plies] = lines
    return lines

def _search_final_q(mcts, eng, sims: int) -> float:
    """Root Q of a fresh search from the final position, White POV."""
    tree = RustMCTS([eng.copy()], mcts._parallel_sims)
    tree.set_add_dirichlet(False)
    mcts.run_search(tree, int(sims))
    q = float(tree.get_values()[0])
    return q if eng.side_to_move() == 0 else -q


# Result of the last resign-threshold calibration — so a test can compare the
# self-play counter with what the archive answers on the same games.
_LAST_FALSE_RESIGNS = 0
_LAST_RESIGN_VERDICTS = 0


def generate_games(net: nn.Module, cfg: Config, device: torch.device, iteration: int = 0,
                   mcts: Optional[UltraFastMCTS] = None) -> List[Sample]:
    """Self-play with a slot pool.

    By the end of a batch two or three of 32 games are still alive, and a call for 16 leaves
    costs twice as much per leaf as a full one (measured 15.09: 290 against 143 us) —
    the GPU is bound by kernel launches, not by arithmetic. So as soon as a game
    ends, the next one takes its slot.

    Refilling is safe for temperature because each game has its own move
    counter (`ply`), not one per batch: otherwise a new game would immediately run in
    `--temperature-late` mode, without diversity.

    `--park-after-plies N` (0 = off) takes off the batch a game that has played N
    plies in a row, and `--park-tail` parks the rest of the pool at the end of an iteration; both
    go into the shared `_PARKED_GAMES` queue and are finished later in a full batch
    by the same search. The price is that their positions reach the buffer an iteration or two later."""
    if mcts is None:
        mcts = _make_mcts(net, cfg, device, cfg.mcts_batch, add_dirichlet=True)
    all_samples: List[Sample] = []

    # The archive is separate from the training buffer: the buffer is a ring and keeps
    # only full-search positions, the archive keeps everything forever (fast ones too, plus game properties).
    arch = None
    if getattr(cfg, "archive_dir", ""):
        arch = archive_mod.ArchiveWriter(
            cfg.archive_dir, iteration,
            int(np.asarray(CapablancaEngine().get_board_tensor()).size))

    # Groups: each has its own tree and its own batch on the GPU. While the GPU
    # computes one group's batch, the CPU collects leaves and plays moves in another.
    n_groups = max(1, int(getattr(cfg, "selfplay_groups", 1)))
    slots = max(1, min(cfg.mcts_batch * n_groups, cfg.games_per_iter))
    n_groups = min(n_groups, slots)
    bounds = [slots * g // n_groups for g in range(n_groups + 1)]
    group_of = [0] * slots
    for g in range(n_groups):
        for i in range(bounds[g], bounds[g + 1]):
            group_of[i] = g
    park_after = max(0, int(cfg.park_after_plies))
    park_tail = bool(cfg.park_tail)

    engines: List = [None] * slots
    histories: List[List] = [[] for _ in range(slots)]
    resign_counts = [[0, 0] for _ in range(slots)]
    resigned = [False] * slots
    adjudicated: List[Optional[float]] = [None] * slots
    enable_resign = [True] * slots
    # A game without the right to resign: (ply counter, side) of the first threshold
    # trigger, None — not yet. Needed to measure the share of false resignations.
    would_resign: List[Optional[tuple]] = [None] * slots
    ply = [0] * slots        # plies in THIS game, from its first move
    stint = [0] * slots      # plies since the game landed in this slot
    live = [False] * slots
    opening_line: List[Optional[list]] = [None] * slots
    rand_until = [0] * slots   # up to which ply the game moves randomly

    # Opening book: full enumeration of the first N plies (--opening-plies).
    # New game k plays line k cyclically.
    openings: list = _get_opening_lines(cfg.opening_plies)
    restart_pool: list = []
    if getattr(cfg, "archive_restart_fraction", 0.0) > 0.0 and getattr(cfg, "archive_restart_pool", ""):
        try:
            import json as _json
            with open(cfg.archive_restart_pool, "r", encoding="utf-8") as _f:
                _rp = _json.load(_f)
            restart_pool = _rp.get("pool", _rp) if isinstance(_rp, dict) else _rp
            print(f"  RGSC: пул рестартов {len(restart_pool)} поз. (доля {cfg.archive_restart_fraction:.2f})", flush=True)
        except Exception as _e:
            print(f"  ⚠️ RGSC: не удалось загрузить пул {cfg.archive_restart_pool}: {_e}", flush=True)

    placed = 0               # games seated into slots per iteration (budget)
    started = 0              # of them started from scratch
    done = 0                 # games finished
    pos_count = 0
    parked_n = resumed_n = 0
    mate_w = mate_b = draws = adjudications = 0
    resign_w = resign_b = 0
    timeout_w = timeout_b = timeout_d = 0
    draw_kind: dict = {}     # draw reason → how many games
    # Calibration of the resign threshold on played-out games (--resign-playthrough).
    pt_done = pt_verdicts = pt_wrong_draw = pt_wrong_win = 0
    pt_extra_plies = 0
    reported = 0             # how many games already went into report rows

    def _take(i: int) -> bool:
        """Seat the parked game into slot i, or a new one. False = nothing to seat.

        The iteration budget is NEW games (`games_per_iter`); a game taken from the
        queue does not spend the budget. Once the new ones run out, nobody else is seated
        (the queue also waits for the next iteration)."""
        nonlocal placed, started, resumed_n
        if started >= cfg.games_per_iter:
            live[i] = False
            return False
        if _PARKED_GAMES:
            g = _PARKED_GAMES.popleft()
            engines[i] = g["engine"]
            histories[i] = g["history"]
            resign_counts[i] = g["resign_counts"]
            enable_resign[i] = g["enable_resign"]
            would_resign[i] = g["would_resign"]
            ply[i] = g["ply"]
            opening_line[i] = g.get("opening")
            rand_until[i] = g.get("rand_until", 0)
            resumed_n += 1
        else:
            eng = CapablancaEngine()
            histories[i] = []
            resign_counts[i] = [0, 0]
            # LC0 resign playthrough: share of games without the right to resign — to calibrate the threshold.
            enable_resign[i] = np.random.random() >= cfg.resign_playthrough
            would_resign[i] = None
            ply[i] = 0
            opening_line[i] = openings[started % len(openings)] if openings else None
            _ob = len(opening_line[i]) if opening_line[i] else 0
            rand_until[i] = (_ob + cfg.random_plies
                             if cfg.random_plies > 0
                             and np.random.random() < cfg.random_plies_fraction else 0)
            if (restart_pool and getattr(cfg, "archive_restart_fraction", 0.0) > 0.0
                    and np.random.random() < cfg.archive_restart_fraction):
                entry = restart_pool[int(np.random.randint(len(restart_pool)))]
                ok = True
                for _m in entry.get("moves", []):
                    _legal = eng.get_legal_moves_int()
                    if int(_m) not in _legal:
                        ok = False; break
                    eng.make_move_int(int(_m))
                if ok:
                    ply[i] = len(entry.get("moves", []))
                    opening_line[i] = None
                    rand_until[i] = 0
                else:
                    eng = CapablancaEngine()
            engines[i] = eng
            started += 1
        placed += 1
        resigned[i] = False
        adjudicated[i] = None
        stint[i] = 0
        live[i] = True
        return True

    def _park(i: int) -> None:
        """Take a game off the batch without finishing it: the slot is needed by others."""
        nonlocal parked_n
        _PARKED_GAMES.append({
            "engine": engines[i],
            "history": histories[i],
            "resign_counts": resign_counts[i],
            "enable_resign": enable_resign[i],
            "would_resign": would_resign[i],
            "ply": ply[i],
            "opening": opening_line[i],
            "rand_until": rand_until[i],
        })
        parked_n += 1

    def _finish(i: int) -> None:
        """The game is over: determine the outcome and put the positions into the buffer."""
        nonlocal done, pos_count
        nonlocal mate_w, mate_b, draws, adjudications
        nonlocal resign_w, resign_b, timeout_w, timeout_b, timeout_d
        nonlocal pt_done, pt_verdicts, pt_wrong_draw, pt_wrong_win, pt_extra_plies
        eng = engines[i]
        if resigned[i]:
            # Resignation: the side that moved last lost.
            last_side = histories[i][-1][2] if histories[i] else 0
            result = -1.0 if last_side == 0 else 1.0
            if result > 0: resign_w += 1
            else:          resign_b += 1
        elif adjudicated[i] is not None:
            result = adjudicated[i]
            adjudications += 1
            if result > 0: mate_w += 1
            else:          mate_b += 1
        elif eng.is_game_over():
            result = eng.game_result()
            if result == 1.0:    mate_w += 1
            elif result == -1.0: mate_b += 1
            else:
                draws += 1
                # Stalemate (a missed win) and the 50-move rule (failure to convert) are different diagnoses.
                draw_kind[eng.draw_reason()] = draw_kind.get(eng.draw_reason(), 0) + 1
        else:
            if cfg.timeout_search_target:
                result = _search_final_q(mcts, eng, cfg.timeout_search_sims)
            else:
                result = 0.0 if cfg.timeout_as_draw else eng.material_result()
            if result > 0.5:    timeout_w += 1
            elif result < -0.5: timeout_b += 1
            else:               timeout_d += 1

        total_plies = len(histories[i])

        # In a game without the right to resign we compare the verdict with the real
        # outcome: the side that "would have resigned" must have lost. A draw or its win
        # is a false resignation (in a normal game the position would get a wrong value label).
        if not enable_resign[i]:
            pt_done += 1
            if would_resign[i] is not None:
                wr_ply, wr_side = would_resign[i]
                pt_verdicts += 1
                pt_extra_plies += max(0, total_plies - wr_ply)
                lost = (result < -0.5) if wr_side == 0 else (result > 0.5)
                if not lost:
                    if abs(result) < 0.5:
                        pt_wrong_draw += 1
                    else:
                        pt_wrong_win += 1

        if arch is not None:
            if resigned[i]:
                term = archive_mod.TERM_RESIGN
            elif adjudicated[i] is not None:
                term = archive_mod.TERM_ADJUDICATED
            elif eng.is_game_over():
                if abs(result) > 0.5:
                    term = archive_mod.TERM_MATE
                else:
                    term = archive_mod.DRAW_REASON_TO_TERM.get(
                        eng.draw_reason(), archive_mod.TERM_DRAW_RULE)
            else:
                term = archive_mod.TERM_LIMIT
            g_id = arch.add_game(
                result=int(round(result)) if abs(result) > 0.5 else 0,
                plies=total_plies, term=term,
                playthrough=not enable_resign[i],
                # would_resign stores the PLY COUNTER (it grows until the threshold check);
                # the archive needs the position number — one less.
                resign_ply=(would_resign[i][0] - 1 if would_resign[i] else -1),
                resign_side=(would_resign[i][1] if would_resign[i] else -1))
            for k, entry in enumerate(histories[i]):
                if entry[0] is None or entry[1] is None:
                    continue
                arch.add_position(
                    entry[0], entry[1][0], entry[1][1], game=g_id, ply=k,
                    side=entry[2], full=bool(entry[4]),
                    root_q=entry[3] if entry[3] is not None else 0.0,
                    root_d=entry[6] if len(entry) > 6 else None,
                    move=entry[5] if len(entry) > 5 else -1,
                    move_raw=entry[7] if len(entry) > 7 else -1)

        for k, entry in enumerate(histories[i]):
            board_np, pol_sparse, side = entry[0], entry[1], entry[2]
            # Playout cap: fast-search positions do not go into training.
            if cfg.playout_cap_train_only_full and len(entry) > 4 and not entry[4]:
                continue
            if board_np is None or pol_sparse is None:
                continue
            v = result if side == 0 else -result
            draw_target = -1.0   # sentinel → WDL is reconstructed from v (legacy)
            # The value target is a mix of the outcome z and the root search evaluation
            # (KataGo/LC0): pure z is noisy, one late mistake flips the labels of all
            # earlier positions. entry[3]=root_Q, entry[6]=root_D, POV of the side to move.
            if cfg.value_q_weight > 0.0:
                root_q = entry[3]
                root_d = entry[6] if len(entry) > 6 else None
                if root_q is not None:
                    w = cfg.value_q_weight
                    v = (1.0 - w) * v + w * float(root_q)
                    if root_d is not None:
                        z_is_draw = 1.0 if abs(result) < 1e-6 else 0.0
                        draw_target = (1.0 - w) * z_is_draw + w * float(root_d)
            # MLH: plies left until the end of the recorded game (last position = 1).
            remaining = max(0, total_plies - k)
            mlh_norm = min(1.0, remaining / MLH_PLY_NORM)
            # Future-head target: our next move (two plies ahead), -1 if there is none.
            future_idx = histories[i][k + 2][5] if k + 2 < total_plies else -1
            all_samples.append(
                pack_sample_sparse(board_np, pol_sparse, float(v),
                                   float(mlh_norm), int(future_idx),
                                   float(draw_target),
                                   entry[8] if len(entry) > 8 else None,
                                   entry[9] if len(entry) > 9 else None))
            pos_count += 1
        done += 1

    def _report() -> None:
        """Report line — the same one printed per batch before."""
        total_w = mate_w + resign_w + timeout_w
        total_b = mate_b + resign_b + timeout_b
        total_d = draws + timeout_d
        counted = total_w + total_b + total_d
        sanity = "" if counted == done else f" ⚠️ sanity {counted}/{done}"
        extra = ""
        if draw_kind:
            names = {0: "пат", 1: "50 ходов", 2: "повторение", 3: "мало материала"}
            extra += " | ничьи: " + ", ".join(
                f"{names.get(k, '?')} {v}" for k, v in sorted(draw_kind.items()))
        if park_after or park_tail:
            extra += (f" | отложено {parked_n}, подхвачено {resumed_n}, "
                     f"ждут {len(_PARKED_GAMES)}")
        # "limit" = hit max_game_length: the outcome is awarded by material
        # (or a draw with --timeout-as-draw).
        print(f"  Партий {done}/{cfg.games_per_iter}: {pos_count} позиций | "
              f"W={total_w} (мат {mate_w}, сдача {resign_w}, лимит {timeout_w}) · "
              f"B={total_b} (мат {mate_b}, сдача {resign_b}, лимит {timeout_b}) · "
              f"D={total_d} (по правилам {draws}, лимит {timeout_d}){sanity}{extra}")

    for i in range(slots):
        _take(i)
    if not any(live):
        return all_samples
    # The tree is reused: tree.make_move shifts the root to the chosen child
    # and keeps the subtree (2-3x search quality for the same price); the freed
    # slot gets a new tree through reset_game. The game number in a group's tree is
    # local: slot minus the group start.
    # The search seed is set only by tests and A/B; without it self-play differs every time.
    _seed = getattr(cfg, "search_seed", None)
    trees = [mcts.new_tree(engines[bounds[g]:bounds[g + 1]],
                           seed=None if _seed is None else _seed + g)
             for g in range(n_groups)]

    visit_entropies: List[float] = []
    cfg._last_visit_entropy = None

    def _play_group(g: int, use_full_search: bool) -> None:
        """The search of group g is over: write the positions, play the moves, refill the slots."""
        nonlocal reported
        tree = trees[g]
        lo, hi = bounds[g], bounds[g + 1]
        sparse_pols = tree.get_policies_sparse()
        # Outcome proven by bounds. -1 = nothing proven, do not interfere.
        proven_moves = tree.get_best_moves()
        raw_vals  = tree.get_values()
        raw_draws = tree.get_draws()
        gumbel = cfg.policy_target_mode == "gumbel"
        need_child_stats = gumbel or cfg.enable_q_head
        child_stats = tree.get_root_children_stats() if need_child_stats else None
        values_np = np.array(raw_vals,  dtype=np.float32)
        draws_np  = np.array(raw_draws, dtype=np.float32)

        # Slots that free up on this step: we fill them AFTER the pass, otherwise a
        # new game would fall under someone else's policy/value of the same step.
        freed: List[int] = []
        to_park: List[int] = []

        for game_idx in [i for i in range(lo, hi) if live[i]]:
            eng = engines[game_idx]
            legal = eng.get_legal_moves_int()
            if not legal:
                tree.set_game_finished(game_idx - lo)
                freed.append(game_idx)
                continue

            side = eng.side_to_move()
            pol_idx_raw, pol_val_raw = sparse_pols[game_idx - lo]
            pol_lookup = {
                int(idx): float(val)
                for idx, val in zip(pol_idx_raw, pol_val_raw)
            }
            root_v_raw = float(values_np[game_idx - lo]) if game_idx - lo < len(values_np) else 0.0
            root_d_raw = float(draws_np[game_idx - lo]) if game_idx - lo < len(draws_np) else 0.0
            keep_position = (
                (not cfg.playout_cap_train_only_full) or use_full_search
            )
            legal_idx = (np.asarray([
                eng.move_int_to_policy_idx(m) for m in legal
                if eng.move_int_to_policy_idx(m) is not None
            ], dtype=np.int16) if keep_position else None)
            # The archive needs the fast positions too (they are useless for training but
            # they are a full record of the game). Board encoding: 22 us, ~0.1% of an iteration.
            pol_q_arr = None
            if keep_position or arch is not None:
                board_np = np.asarray(eng.get_board_tensor(), dtype=np.float32)
                if gumbel and game_idx - lo < len(child_stats):
                    c_idx, c_pri, c_vis, c_q = child_stats[game_idx - lo]
                    g_idx, g_val = gumbel_improved_policy(
                        c_idx, c_pri, c_vis, c_q, root_v_raw,
                        maxvisit_init=cfg.gumbel_maxvisit_init,
                        value_scale=cfg.gumbel_value_scale,
                    )
                    pol_sparse = (
                        np.asarray(g_idx, dtype=np.int16),
                        np.asarray(g_val, dtype=np.float16),
                    )
                    if keep_position:
                        pv = np.asarray(pol_val_raw, dtype=np.float64)
                        pv = pv[pv > 0]
                        if len(pv) > 0:
                            visit_entropies.append(float(-np.sum(pv * np.log(pv + 1e-12))))
                else:
                    pol_sparse = (
                        np.asarray(pol_idx_raw, dtype=np.int16),
                        np.asarray(pol_val_raw, dtype=np.float16),
                    )
                if cfg.enable_q_head and child_stats is not None and game_idx - lo < len(child_stats):
                    c_idx, _, c_vis, c_q = child_stats[game_idx - lo]
                    q_map = {int(mi): float(mq) for mi, mv, mq in zip(c_idx, c_vis, c_q) if int(mv) >= 2}
                    pol_q_arr = np.array(
                        [q_map.get(int(mi), np.nan) for mi in pol_sparse[0]],
                        dtype=np.float16,
                    )
            else:
                board_np = None
                pol_sparse = None
            # [3]=root_Q, [4]=whether the search was full, [5]=canonical index of the chosen
            # move and [7]=the same move in board coordinates (both are filled in below
            # after the choice, hence the list), [6]=root_D for the full WDL,
            # [8]=legal_idx, [9]=optional per-move Q(s,a) targets.
            histories[game_idx].append(
                [board_np, pol_sparse, side, root_v_raw, use_full_search, -1,
                 root_d_raw, -1, legal_idx, pol_q_arr])

            # Temperature by THIS game's counter, not the pool's. After
            # temperature_moves it decays linearly to temperature_late over 20 plies.
            gply = ply[game_idx]
            if gply < cfg.temperature_moves:
                tau = cfg.temperature
            elif gply < cfg.temperature_moves + 20:
                progress = (gply - cfg.temperature_moves) / 20.0
                tau = cfg.temperature * (1 - progress) + cfg.temperature_late * progress
            else:
                tau = cfg.temperature_late

            raw = np.array([
                pol_lookup.get(eng.move_int_to_policy_idx(m), 0.0)
                for m in legal
            ], dtype=np.float64)

            if tau < 0.01:
                # tau≈0 = hard argmax (1/0 = inf → NaN)
                if np.isfinite(raw).all() and raw.max(initial=0.0) > 0.0:
                    move = int(legal[int(np.argmax(raw))])
                else:
                    move = int(np.random.choice(legal))
            else:
                if np.isfinite(raw).all() and raw.max(initial=0.0) > 0.0:
                    raw = np.power(np.maximum(raw, 1e-8), 1.0 / tau)
                    s = raw.sum()
                    probs = raw / s if s > 0 else np.ones(len(legal)) / len(legal)
                else:
                    probs = np.ones(len(legal)) / len(legal)
                move = int(np.random.choice(legal, p=probs))

            # A proven mate beats the visit count (lc0 rule
            # GetBestChildrenNoTemperature): it needs three visits, and by
            # visits it lost to a move that was spun two hundred times. Measured:
            # 9 lost wins out of 12. Only the played move is substituted.
            _pm = int(proven_moves[game_idx - lo]) if game_idx - lo < len(proven_moves) else -1
            if _pm >= 0:
                for _cand in legal:
                    if eng.move_int_to_policy_idx(_cand) == _pm:
                        move = int(_cand)
                        break

            # The book and random plies substitute only the played move, not the training target.
            ol = opening_line[game_idx]
            if ol is not None and gply < len(ol):
                move = int(ol[gply])
            elif gply < rand_until[game_idx]:
                move = int(np.random.choice(legal))

            _mpidx = eng.move_int_to_policy_idx(move)
            histories[game_idx][-1][5] = _mpidx if _mpidx is not None else -1
            histories[game_idx][-1][7] = int(move)

            eng.make_move_int(move)
            tree.make_move(game_idx - lo, move)  # tree reuse
            ply[game_idx] += 1
            stint[game_idx] += 1

            if eng.is_game_over():
                tree.set_game_finished(game_idx - lo)
                freed.append(game_idx)
                continue

            # Resignation by WDL (as in LC0): P(L) = (1 - Q - D) / 2. In games without the
            # right to resign the threshold is still computed, but only remembers where the resignation would have been.
            if ply[game_idx] >= cfg.resign_min_move:
                q = float(values_np[game_idx - lo]) if game_idx - lo < len(values_np) else 0.0
                d = float(draws_np[game_idx - lo])  if game_idx - lo < len(draws_np)  else 0.0
                p_loss = max(0.0, min(1.0, (1.0 - q - d) / 2.0))
                _wdl_thr = (cfg.resign_wdl_early
                            if iteration < cfg.resign_warmup_iters
                            else cfg.resign_wdl_threshold)
                _q_thr = (cfg.resign_threshold_early
                          if iteration < cfg.resign_warmup_iters
                          else cfg.resign_threshold)
                # Fires if EITHER P(L) is large OR Q is small (old
                # checkpoints have D=0).
                should_resign = p_loss > _wdl_thr or q < _q_thr
                if should_resign:
                    resign_counts[game_idx][side] += 1
                else:
                    resign_counts[game_idx][side] = 0

                if resign_counts[game_idx][side] >= cfg.resign_consec:
                    if enable_resign[game_idx]:
                        resigned[game_idx] = True
                        # Rust does not see a resignation: without this a dead game
                        # keeps taking leaves in the batches.
                        tree.set_game_finished(game_idx - lo)
                        freed.append(game_idx)
                        continue
                    if would_resign[game_idx] is None:
                        # We remember the FIRST trigger: the moment to compare is
                        # when the resignation would have happened.
                        would_resign[game_idx] = (ply[game_idx], side)

            # Adjudicator (behind --adjudicate): advantage ≥8 (pawn=1), ≥20 plies
            # (halfmove_clock) without captures or pawn moves, ≥15 full moves.
            adj = eng.adjudication_result() if cfg.adjudicate else None
            if adj is not None and cfg.adjudicate_q_gate > 0.0:
                # Network confirmation in the spirit of lc0: root_v_raw (POV of the side to move,
                # before the move) is converted to White POV and must agree with the adj verdict (±1).
                # Cuts off fortresses and positional compensation.
                root_v_white = root_v_raw if side == 0 else -root_v_raw
                if root_v_white * adj < cfg.adjudicate_q_gate:
                    adj = None
            if adj is not None:
                adjudicated[game_idx] = adj
                tree.set_game_finished(game_idx - lo)
                freed.append(game_idx)
                continue

            if ply[game_idx] >= cfg.max_game_length:
                # Length limit: the outcome is in _finish (material or draw).
                tree.set_game_finished(game_idx - lo)
                freed.append(game_idx)
                continue

            if park_after and stint[game_idx] >= park_after:
                # Park: the game is alive but holds the slot too long.
                tree.set_game_finished(game_idx - lo)
                to_park.append(game_idx)

        # Iteration tail: no new games, at most half the group alive, and
        # every network call costs double per leaf. The remainder is cheaper to
        # park: it will be finished next iteration in a full pool. The queue is not
        # checked: after the budget is exhausted _take does not touch it, and the check
        # prevented the second group from parking its own tail.
        if park_tail and started >= cfg.games_per_iter and not to_park:
            still_live = [i for i in range(lo, hi) if live[i] and i not in freed]
            if 0 < len(still_live) <= max(1, (hi - lo) // 2):
                for i in still_live:
                    tree.set_game_finished(i - lo)
                to_park.extend(still_live)

        for game_idx in freed:
            _finish(game_idx)
        for game_idx in to_park:
            _park(game_idx)
        for game_idx in freed + to_park:
            live[game_idx] = False
            if _take(game_idx):
                tree.reset_game(game_idx - lo, engines[game_idx])
        if done - reported >= slots:
            reported = done
            _report()

    def _group_live(g: int) -> bool:
        return any(live[bounds[g]:bounds[g + 1]])

    def _start(g: int):
        # Playout Cap Randomization: a share of moves is searched with the short search;
        # the decision is shared for the whole group step.
        full = np.random.random() >= cfg.fast_sim_fraction
        sims = cfg.simulations if full else cfg.fast_simulations
        return mcts.search_steps(trees[g], sims, slot=g), full

    # The group's search is a generator (UltraFastMCTS.search_steps): next() waits for
    # the GPU to answer the previous batch, applies it and queues the next one; the GPU
    # meanwhile computes the neighbouring group's batch.
    running: List = [None] * n_groups
    while any(live):
        for g in range(n_groups):
            if running[g] is None:
                if not _group_live(g):
                    continue
                running[g] = _start(g)
            try:
                next(running[g][0])
            except StopIteration:
                full = running[g][1]
                running[g] = None
                _play_group(g, full)
                if _group_live(g):
                    running[g] = _start(g)
                    try:
                        next(running[g][0])
                    except StopIteration:
                        # A search with no batch at all (all roots solved) — the moves
                        # are made by the next pass around the ring.
                        running[g] = (iter(()), running[g][1])

    if done > reported:
        _report()
    if (park_after or park_tail) and _PARKED_GAMES:
        print(f"  Отложено на следующую итерацию: {len(_PARKED_GAMES)} партий "
              f"(позиции попадут в буфер, когда они доиграются)")

    if arch is not None:
        n_arch = arch.close()
        print(f"  📚 Архив iter {iteration}: {n_arch:,} позиций "
              f"({arch.rows - sum(arch.pos['full']):,} быстрых), "
              f"{len(arch.games['result']):,} партий")

    # Resign-threshold calibration. Counted only over played-out games where
    # the verdict had time to accumulate: the rest say nothing about the threshold.
    global _LAST_FALSE_RESIGNS, _LAST_RESIGN_VERDICTS
    _LAST_FALSE_RESIGNS = pt_wrong_draw + pt_wrong_win
    _LAST_RESIGN_VERDICTS = pt_verdicts
    cfg._last_visit_entropy = float(np.mean(visit_entropies)) if visit_entropies else None
    if pt_verdicts > 0:
        wrong = pt_wrong_draw + pt_wrong_win
        print(f"  Сдача: приговоров в доигранных партиях {pt_verdicts} "
              f"(из {pt_done}), ложных {wrong} "
              f"({100.0 * wrong / pt_verdicts:.1f}%: ничьих {pt_wrong_draw}, "
              f"побед {pt_wrong_win}) · сдача экономит "
              f"{pt_extra_plies / pt_verdicts:.0f} полуходов на партию")

    # KLD early-exit statistics
    if cfg.kld_enabled and cfg.kld_threshold > 0.0:
        _ks = mcts.kld_stats()
        if _ks['calls'] > 0:
            print(f"  KLD: exit_rate={_ks['exit_rate']*100:.0f}% "
                  f"savings={_ks['savings']*100:.0f}% (за {_ks['calls']} MCTS вызовов)")

    return all_samples


# ── Dataset ───────────────────────────────────────────────────────────────────

def value_to_wdl(v: float) -> np.ndarray:
    """
    Convert v∈[-1,1] → [P(Win), P(Draw), P(Loss)].

    Linear mapping that preserves Q = P(Win) - P(Loss) = v:
      p_win = max(0, v), p_loss = max(0, -v), p_draw = 1 - |v|
    (v=+0.5 → [0.5, 0.5, 0.0]). The old sqrt variant gave v=0.5 → Q=0.71, an
    inconsistent target; for v ∈ {-1,0,+1} both are identical.
    """
    v = float(np.clip(v, -1.0, 1.0))
    p_win  = max(0.0, v)
    p_loss = max(0.0, -v)
    p_draw = max(0.0, 1.0 - abs(v))
    return np.array([p_win, p_draw, p_loss], dtype=np.float32)


def value_draw_to_wdl(v: float, d: float) -> np.ndarray:
    """[W, D, L] from value v=W−L and the search's draw prob d (full-WDL Q-blend):
    W=(1−d+v)/2, L=(1−d−v)/2. Falls back to value_to_wdl when d<0 (sentinel)."""
    if d < 0.0:
        return value_to_wdl(v)
    v = float(np.clip(v, -1.0, 1.0))
    d = float(np.clip(d, 0.0, 1.0))
    p_win  = max(0.0, (1.0 - d + v) / 2.0)
    p_loss = max(0.0, (1.0 - d - v) / 2.0)
    p_draw = max(0.0, d)
    s = p_win + p_draw + p_loss
    if s <= 1e-8:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return np.array([p_win / s, p_draw / s, p_loss / s], dtype=np.float32)


def _collate_batch(samples: List[CompactSample]):
    """Pack a small list of samples into batched tensors.

    Not called by train_epoch any more (it uses ReplayBuffer.collate_indices);
    kept as the reference for what that method must produce. The old
    SelfPlayDataset pre-stacked all `train_steps * batch_size` samples: ~70 GB
    RAM on the 1M buffer, i.e. swap."""
    boards_np = np.stack([s[0].astype(np.float32) for s in samples]).reshape(
        -1, CapablancaNet.INPUT_PLANES, CapablancaNet.BOARD_H, CapablancaNet.BOARD_W
    )
    policies_np = np.stack([unpack_policy(s[1]) for s in samples])
    # s[5] = draw target of the Q-blend; absent or <0 → value_to_wdl.
    wdl_np = np.stack([
        value_draw_to_wdl(float(s[2]), float(s[5])) if len(s) > 5
        else value_to_wdl(float(s[2]))
        for s in samples
    ])
    mlh_np = np.array(
        [float(s[3]) if len(s) > 3 else 0.0 for s in samples],
        dtype=np.float32,
    )
    future_np = np.array(
        [int(s[4]) if len(s) > 4 else -1 for s in samples],
        dtype=np.int64,
    )
    legal_masks = np.ones((len(samples), 7000), dtype=bool)
    for i, s in enumerate(samples):
        legal = np.asarray(s[6] if len(s) > 6 else [], dtype=np.int64)
        if len(legal):
            legal_masks[i] = False
            legal_masks[i, legal] = True
    return (
        torch.from_numpy(boards_np),
        torch.from_numpy(policies_np),
        torch.from_numpy(wdl_np),
        torch.from_numpy(mlh_np),
        torch.from_numpy(future_np),
        torch.from_numpy(legal_masks),
    )


# ── Training step ─────────────────────────────────────────────────────────────

def compute_policy_surprise_weights(
    policies: torch.Tensor,
    log_probs: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """KataGo-style per-sample policy surprise weights: (1 - alpha) + alpha * KL / mean(KL)."""
    if alpha <= 0.0:
        return torch.ones(policies.size(0), device=policies.device, dtype=log_probs.dtype)
    ce = -(policies * log_probs).sum(dim=1)
    target_entropy = -(policies * torch.log(policies.clamp_min(1e-12))).sum(dim=1)
    kl = (ce - target_entropy).detach().clamp_min(0.0)
    mean_kl = kl.mean().clamp_min(1e-6)
    w = (1.0 - alpha) + alpha * (kl / mean_kl)
    w = w.clamp(0.1, 4.0)
    return w / w.mean().clamp_min(1e-6)


def effective_kl_anchor_weight(cfg: Config, iteration: int) -> float:
    """Linearly decay Kickstarting KL anchor weight from kl_anchor_weight to kl_anchor_min_weight."""
    if not cfg.kl_anchor or cfg.kl_anchor_weight <= 0.0:
        return 0.0
    if cfg.kl_anchor_decay_iters <= 0:
        return cfg.kl_anchor_weight
    t = min(1.0, max(0.0, (iteration - 1) / max(1, cfg.kl_anchor_decay_iters)))
    return cfg.kl_anchor_weight + t * (cfg.kl_anchor_min_weight - cfg.kl_anchor_weight)


@torch.no_grad()
def apply_spectral_clip(net: nn.Module, max_ratio: float = 2.5,
                        strength: float = 0.5, power_iters: int = 3) -> float:
    """Caps dominant singular values relative to Frobenius-RMS scale (SingularClip)."""
    ratios = []
    target = net._orig_mod if hasattr(net, "_orig_mod") else net
    for p in target.parameters():
        if p.ndim != 2 or min(p.shape) < 32 or not p.requires_grad:
            continue
        w = p.float()
        m, n = w.shape
        row_idx = int(w.square().sum(dim=1).argmax())
        v = w[row_idx].clone()
        v_norm = float(v.norm())
        if v_norm <= 1e-8:
            continue
        v /= v_norm
        for _ in range(power_iters):
            u = w @ v
            u = u / u.norm().clamp_min(1e-8)
            v = w.t() @ u
            v = v / v.norm().clamp_min(1e-8)
        s1 = float((u @ (w @ v)).abs())
        s_rms = float(w.norm()) / (min(m, n) ** 0.5)
        if s_rms <= 1e-8:
            continue
        ratios.append(s1 / s_rms)
        cap = max_ratio * s_rms
        if s1 > cap:
            delta = strength * (s1 - cap) * torch.outer(u, v)
            p.sub_(delta.to(p.dtype))
    return float(sum(ratios) / len(ratios)) if ratios else 1.0


def train_epoch(net: nn.Module, optimizer: torch.optim.Optimizer,
                buffer: ReplayBuffer, cfg: Config, device: torch.device,
                iteration: int, ema=None, kl_anchor_net: Optional[nn.Module] = None):
    """ema: ModelEMA or None; updated AFTER EACH step. (Once per iteration it was
    ~99% random weights at switchover, so self-play played blind and every game
    hit the length limit.)
    """
    net.train()

    # Each step draws an independent random batch, so steps are not capped by
    # one pass over the buffer.
    effective_steps = max(cfg.min_train_steps, cfg.train_steps)
    # Warn when steps × batch_size covers the buffer more than once.
    coverage = (effective_steps * cfg.batch_size) / max(1, len(buffer))
    if coverage > 1.0:
        print(f"  ℹ️  Буфер {len(buffer):,} поз × ~{coverage:.1f} проходов "
              f"({effective_steps} шагов × batch {cfg.batch_size})")

    total_loss = 0.0
    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_mlh_loss = 0.0
    total_future_loss = 0.0
    total_kl_loss = 0.0
    kl_weight = effective_kl_anchor_weight(cfg, iteration) if kl_anchor_net is not None else 0.0
    steps = 0

    for step_idx in range(effective_steps):
        if cfg.value_balance:
            idx = buffer.sample_balanced_indices(cfg.batch_size)
        elif cfg.blunder_replay_alpha > 0.0:
            idx = buffer.sample_blunder_indices(cfg.batch_size, cfg.blunder_replay_alpha)
        else:
            idx = buffer.sample_indices(cfg.batch_size)
        # NCHW input (channels_last is slower here, see where the model is built).
        boards, policies, values, mlh_targets, future_targets, legal_masks = \
            buffer.collate_indices(idx, device)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            use_aux = (
                getattr(net, "enable_attack_head", False)
                or getattr(net, "enable_hl_gauss_value", False)
                or getattr(net, "early_exit_layer", 0) > 0
                or getattr(net, "enable_optimistic_policy", False)
                or getattr(net, "enable_value_error_head", False)
                or getattr(net, "enable_mtp", False)
            )
            if use_aux:
                logits, wdl_logits, mlh_raw, future_logits, aux = net(boards, return_aux=True)
            else:
                logits, wdl_logits, mlh_raw, future_logits = net(boards)
                aux = None
            logits     = logits.float()
            wdl_logits = wdl_logits.float()

            # Policy: cross-entropy with visit counts as soft labels. The legal
            # mask is opt-in; legacy samples have an all-True mask.
            policy_logits = (logits.masked_fill(~legal_masks, -1e4)
                             if cfg.legal_policy_mask else logits)
            log_probs   = F.log_softmax(policy_logits, dim=1)
            per_sample_policy = -(policies * log_probs).sum(dim=1)
            if cfg.policy_surprise_alpha > 0.0:
                w = compute_policy_surprise_weights(
                    policies, log_probs, cfg.policy_surprise_alpha)
                policy_loss = (per_sample_policy * w).mean()
            else:
                policy_loss = per_sample_policy.mean()

            # WDL: cross-entropy with soft one-hot [Win, Draw, Loss]
            log_wdl    = F.log_softmax(wdl_logits, dim=1)
            value_loss = -(values * log_wdl).sum(dim=1).mean()

            # MLH: MSE between sigmoid(predict) and target ∈ [0, 1] (weight: --mlh-loss-weight).
            if mlh_raw is not None:
                mlh_pred = torch.sigmoid(mlh_raw.float().squeeze(-1))
                mlh_loss = F.mse_loss(mlh_pred, mlh_targets)
            else:
                mlh_loss = torch.zeros((), device=device)

            # Future move: cross-entropy with hard target (policy idx of move k+2).
            # Mask samples with future_idx < 0 (game end / old samples without target).
            if future_logits is not None:
                fmask = future_targets >= 0
                if fmask.any():
                    future_loss = F.cross_entropy(
                        future_logits.float()[fmask], future_targets[fmask]
                    )
                else:
                    future_loss = torch.zeros((), device=device)
            else:
                future_loss = torch.zeros((), device=device)

            loss = (policy_loss
                    + cfg.value_loss_weight * value_loss
                    + cfg.mlh_loss_weight * mlh_loss
                    + cfg.future_loss_weight * future_loss)

            if aux:
                if "attack" in aux:
                    att_tgt = compute_attack_maps_gpu(boards)
                    att_loss = F.binary_cross_entropy_with_logits(aux["attack"].float(), att_tgt)
                    loss = loss + 0.15 * att_loss
                if "hl_gauss" in aux:
                    q_tgt = values[:, 0] - values[:, 2]
                    hl_tgt = hl_gauss_targets(q_tgt, n_bins=aux["hl_gauss"].shape[-1])
                    hl_loss = -(hl_tgt * F.log_softmax(aux["hl_gauss"].float(), dim=1)).sum(dim=1).mean()
                    loss = loss + 0.25 * hl_loss
                if "early_policy" in aux and "early_wdl" in aux:
                    ep_logits = (aux["early_policy"].float().masked_fill(~legal_masks, -1e4)
                                 if cfg.legal_policy_mask else aux["early_policy"].float())
                    ep_loss = -(policies * F.log_softmax(ep_logits, dim=1)).sum(dim=1).mean()
                    ev_loss = -(values * F.log_softmax(aux["early_wdl"].float(), dim=1)).sum(dim=1).mean()
                    loss = loss + 0.3 * (ep_loss + cfg.value_loss_weight * ev_loss)
                if "value_err" in aux or "opt_policy" in aux:
                    q_tgt = values[:, 0] - values[:, 2]
                    v_pred_p = F.softmax(wdl_logits.detach(), dim=1)
                    v_pred = v_pred_p[:, 0] - v_pred_p[:, 2]
                    if "value_err" in aux:
                        err_tgt = ((q_tgt - v_pred).square() / 4.0).clamp(0.0, 1.0)
                        loss = loss + 0.15 * F.binary_cross_entropy_with_logits(
                            aux["value_err"].float().squeeze(-1), err_tgt)
                    if "opt_policy" in aux:
                        if "value_err" in aux:
                            sigma = (4.0 * torch.sigmoid(
                                aux["value_err"].float().squeeze(-1).detach()
                            )).clamp_min(0.04).sqrt()
                        else:
                            sigma = 0.5
                        z_score = ((q_tgt - v_pred) / sigma).clamp(-3.0, 3.0)
                        w_opt = torch.sigmoid(2.0 * (z_score - 0.5))
                        w_opt = w_opt / w_opt.mean().clamp_min(1e-4)
                        op_logits = (aux["opt_policy"].float().masked_fill(~legal_masks, -1e4)
                                     if cfg.legal_policy_mask else aux["opt_policy"].float())
                        op_ce = -(policies * F.log_softmax(op_logits, dim=1)).sum(dim=1)
                        loss = loss + 0.5 * (w_opt * op_ce).mean()
                if "q_move" in aux:
                    q_pred = torch.tanh(aux["q_move"].float())
                    q_tgt_mat, q_mask = buffer.collate_q_targets(idx, device)
                    q_row_n = float(q_pred.shape[0])
                    if q_mask is not None and q_mask.any():
                        has_q_rows = q_mask.any(dim=1)
                        n_has = float(has_q_rows.sum().item())
                        q_loss = F.smooth_l1_loss(q_pred[q_mask], q_tgt_mat[q_mask]) * (n_has / q_row_n)
                        no_q_rows = ~has_q_rows
                    else:
                        q_loss = torch.zeros((), device=device)
                        no_q_rows = torch.ones(q_pred.shape[0], dtype=torch.bool, device=device)
                    if no_q_rows.any():
                        n_no = float(no_q_rows.sum().item())
                        q_tgt_root = values[no_q_rows, 0] - values[no_q_rows, 2]
                        top_m = policies[no_q_rows].argmax(dim=1)
                        q_top = q_pred[no_q_rows].gather(1, top_m.unsqueeze(1)).squeeze(1)
                        q_loss = q_loss + F.smooth_l1_loss(q_top, q_tgt_root) * (n_no / q_row_n)
                    loss = loss + 0.25 * q_loss
                if "mtp_tokens" in aux and cfg.enable_mtp:
                    reply_pol, reply_mask, follow_pol, follow_mask = buffer.collate_mtp_targets(idx, device)
                    if reply_mask.any():
                        raw_net = getattr(net, "_orig_mod", net)
                        reply_logits, follow_logits = raw_net.mtp_head(
                            aux["mtp_tokens"], policies, reply_pol)
                        r_ce = -(reply_pol[reply_mask] * F.log_softmax(
                            reply_logits.float()[reply_mask], dim=1)).sum(dim=1).mean()
                        mtp_loss = r_ce
                        if follow_mask.any():
                            f_ce = -(follow_pol[follow_mask] * F.log_softmax(
                                follow_logits.float()[follow_mask], dim=1)).sum(dim=1).mean()
                            mtp_loss = mtp_loss + 0.5 * f_ce
                        loss = loss + cfg.mtp_loss_weight * mtp_loss

            if kl_anchor_net is not None and kl_weight > 0.0:
                with torch.no_grad():
                    a_logits, a_wdl, _, _ = kl_anchor_net(boards)
                    a_logits = a_logits.float()
                    a_wdl = a_wdl.float()
                a_policy_logits = (a_logits.masked_fill(~legal_masks, -1e4)
                                   if cfg.legal_policy_mask else a_logits)
                a_probs = F.softmax(a_policy_logits, dim=1)
                a_wdl_probs = F.softmax(a_wdl, dim=1)
                kl_pol = F.kl_div(log_probs, a_probs, reduction="batchmean")
                kl_wdl = F.kl_div(log_wdl, a_wdl_probs, reduction="batchmean")
                kl_loss = kl_pol + cfg.value_loss_weight * kl_wdl
                loss = loss + kl_weight * kl_loss
            else:
                kl_loss = torch.zeros((), device=device)

        # bfloat16 has the same exponent range as fp32 — GradScaler is not needed
        # and dangerous (the continue below would break scaler.update() state machine).
        loss.backward()
        # NaN/Inf guard: clip_grad_norm_ returns the global norm, non-finite if any
        # gradient is. One device→host sync, instead of one per parameter tensor.
        total_norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if not torch.isfinite(total_norm):
            print("  ⚠️  NaN/Inf в градиентах — пропускаем шаг")
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.step()
        if cfg.spectral_clip_every > 0 and (step_idx + 1) % cfg.spectral_clip_every == 0:
            apply_spectral_clip(net, max_ratio=cfg.spectral_max_ratio)
        if ema is not None:
            ema.update(net)

        # Accumulate on-GPU: no per-step host sync (read every `log_every` steps and at the end).
        total_loss += loss.detach()
        total_policy_loss += policy_loss.detach()
        total_value_loss += value_loss.detach()
        total_mlh_loss += mlh_loss.detach()
        total_future_loss += future_loss.detach()
        total_kl_loss += kl_loss.detach()
        steps += 1

        if steps % cfg.log_every == 0:
            avg_p = float(total_policy_loss) / steps
            avg_v = float(total_value_loss) / steps
            avg_m = float(total_mlh_loss) / steps
            avg_f = float(total_future_loss) / steps
            avg_t = float(total_loss) / steps
            kl_str = (f"  kl={float(total_kl_loss) / steps:.4f} (w={kl_weight:.3f})"
                      if kl_weight > 0.0 else "")
            print(f"    step {steps:4d}/{effective_steps} | "
                  f"policy_loss={avg_p:.4f}  value_loss={avg_v:.4f}  "
                  f"mlh_loss={avg_m:.4f}  future_loss={avg_f:.4f}{kl_str}  total={avg_t:.4f}")

    n = max(steps, 1)
    return {
        "loss": float(total_loss) / n,
        "policy_loss": float(total_policy_loss) / n,
        "value_loss": float(total_value_loss) / n,
        "mlh_loss": float(total_mlh_loss) / n,
        "future_loss": float(total_future_loss) / n,
        "kl_loss": float(total_kl_loss) / n,
        "steps": steps,
    }


# ── Main loop ─────────────────────────────────────────────────────────────────

def _save_atomic(obj, path):
    """torch.save through a temp file: a crash mid-write keeps the old file."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _copy_atomic(src, dst, suffix=".tmp"):
    tmp = dst + suffix
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _ram_latest_path(cfg):
    """This run's latest.pth inside cfg.latest_dir. The directory is shared by
    every run on the machine, so the name carries the checkpoint directory."""
    ckdir = os.path.abspath(cfg.checkpoint_dir)
    tag = hashlib.sha1(ckdir.encode()).hexdigest()[:8]
    return os.path.join(cfg.latest_dir,
                        f"{os.path.basename(ckdir)}-{tag}-latest.pth")


def _arch_metadata(net) -> dict:
    arch = architecture_dict(net)
    return {"arch": arch, "arch_hash": architecture_hash(arch)}


def _check_arch_compatibility(saved_arch, current_arch, allow_mismatch: bool) -> dict:
    if not saved_arch:
        return {}
    mismatch = architecture_mismatch(saved_arch, current_arch)
    if mismatch and not allow_mismatch:
        detail = ", ".join(
            f"{k}: {v['saved']!r} -> {v['current']!r}"
            for k, v in mismatch.items())
        raise RuntimeError(
            "checkpoint architecture mismatch: " + detail
            + ". Pass --allow-arch-mismatch only for an intentional A/B")
    return mismatch


def train(cfg: Config = None):
    if cfg is None:
        cfg = Config()
    _PARKED_GAMES.clear()

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    if cfg.seed >= 0:
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)
        print(f"🎲 seed={cfg.seed} (Rust MCTS сеет себя от времени — полной "
              f"детерминированности не даёт)")
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        print("⚠️  CUDA не найдена, используется CPU — будет медленно")

    # Video-memory ceiling (env only, off by default). At 384 channels
    # a run took 15.5 GB of 16.3 and matches next to it did not have enough memory. Measured
    # 13.09 (project_vram_384ch): a ceiling of 0.75 and 0.88 crashed the training step (live
    # 11.6 and 13.6 GB), so it does not solve the problem.
    frac = float(os.environ.get("CAPA_VRAM_FRACTION", "0") or 0)
    if frac > 0 and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(frac)
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"   Потолок VRAM: {frac:.0%} ({frac * total:.1f} ГБ из {total:.1f})")

    if cfg.use_ema and cfg.ema_decay <= 0:
        steps = max(cfg.min_train_steps, cfg.train_steps)
        cfg.ema_decay = 1.0 - 1.0 / (cfg.ema_window_iters * steps)
        print(f"   EMA: окно {cfg.ema_window_iters:g} итераций × {steps} шагов "
              f"→ decay={cfg.ema_decay:.5f}")

    print(f"🚀 Тренировка на {device}")
    print(f"   Модель:        {cfg.num_channels}ch × {cfg.num_res_blocks} blocks")
    print(f"   Self-play:     {cfg.games_per_iter} игр/итер, {cfg.simulations} симуляций/ход")
    print(f"   MCTS batch:    {cfg.mcts_batch}  parallel_sims={cfg.mcts_parallel_sims}  групп={cfg.selfplay_groups}")
    print(f"   Train batch:   {cfg.batch_size} × до {cfg.train_steps} шагов (≤1 эпохи буфера)")
    print(f"   LR:            {cfg.learning_rate:.2e}  weight_decay={cfg.weight_decay}")
    print(f"   Precision:     BF16 + TF32")
    if cfg.cuda_engine:
        print(f"   Inference:     cuda_engine (FP16 CUDA Graphs)")
    print()

    net = CapablancaNet(**cfg.model_kwargs()).to(device)
    if getattr(net, "enable_optimistic_policy", False):
        net.policy_optimism = cfg.policy_optimism
    if cfg.qat:
        import qat as qat_mod
        n_qat = qat_mod.prepare_qat(net)
        print(f"🧮 INT8 QAT включён: обёрнуто {n_qat} слоёв trunk (res_blocks + transformer_blocks)")
    # NCHW, NOT channels_last: the net is GroupNorm-heavy, and channels_last forces
    # NHWC<->NCHW transposes around every norm. Measured SLOWER by ~10-14%:
    # training 0.88-0.91x, inference 0.86-0.91x (see experiments/perf/).

    if hasattr(torch, "compile"):
        try:
            net = torch.compile(net, dynamic=True)  # dynamic=True — no recompilation on different MCTS batch sizes
            print("✅ torch.compile() применён\n")
        except Exception as e:
            print(f"⚠️  torch.compile() недоступен: {e}\n")

    optimizer = build_optimizer(net, cfg, device)

    # EMA copy of weights for self-play (AlphaZero-style stabilization)
    ema = ModelEMA(net, decay=cfg.ema_decay) if cfg.use_ema else None

    # LR scheduler: linear warmup over WARMUP_ITERS iterations, then cosine
    # (T_0=50, T_mult=2); warm restarts only with --lr-restarts.
    WARMUP_ITERS = 5

    class WarmupCosineScheduler:
        """Linear warmup, then cosine; CosineAnnealingWarmRestarts only if `restarts`,
        otherwise LR stays at eta_min once the first cycle ends.

        With Muon there are two optimizers and two very different LR scales, and
        torch's scheduler only accepts a real `Optimizer`. So the cosine is
        attached to the AdamW half (`cosine_on`) and every group — including
        Muon's — is then set to `its own base LR × the same factor`. With a plain
        AdamW setup `cosine_on is optimizer` and the behaviour is unchanged.
        """

        def __init__(self, optimizer, warmup_iters, T_0, T_mult, eta_min, base_lr,
                     cosine_on=None, restarts=False):
            self.restarts = restarts
            self.warmup_iters = warmup_iters
            self.base_lr = base_lr
            self.optimizer = optimizer
            self._T_0 = T_0
            self._T_mult = T_mult
            self._eta_min = eta_min
            self._base_lrs = [pg['lr'] for pg in optimizer.param_groups]
            self._cosine_on = cosine_on if cosine_on is not None else optimizer
            self._cosine_base = self._cosine_on.param_groups[0]['lr']
            self.reset()

        def reset(self):
            self._iter = 0
            # Restore configured base LRs before building CosineAnnealingWarmRestarts
            self._apply(1.0)
            self.cosine = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self._cosine_on, T_0=self._T_0, T_mult=self._T_mult, eta_min=self._eta_min
            )
            if self.warmup_iters > 0:
                self._apply(1.0 / self.warmup_iters)
            self._last_lr = [self.optimizer.param_groups[0]['lr']]

        def _apply(self, factor):
            # Each group keeps its own scale — a single shared LR would clobber
            # Muon's (which lives ~10x above AdamW's).
            for pg, base in zip(self.optimizer.param_groups, self._base_lrs):
                pg['lr'] = base * factor

        def step(self):
            self._iter += 1
            if self.warmup_iters > 0 and self._iter < self.warmup_iters:
                self._apply((self._iter + 1) / self.warmup_iters)
            else:
                # Without restarts lr stays at the floor: the restart at iter754 (x20 lr)
                # spoiled policy the same way as at iter157.
                if not self.restarts and self.cosine.T_cur + 1 >= self.cosine.T_i:
                    self._apply(self._eta_min / self._cosine_base)
                    self._last_lr = [self.optimizer.param_groups[0]['lr']]
                    return
                self.cosine.step()
                self._apply(self.cosine.get_last_lr()[0] / self._cosine_base)
            self._last_lr = [self.optimizer.param_groups[0]['lr']]

        def get_last_lr(self):
            return self._last_lr

        def state_dict(self):
            return {"cosine": self.cosine.state_dict(), "_iter": self._iter}

        def load_state_dict(self, sd):
            self.cosine.load_state_dict(sd["cosine"])
            self.cosine.base_lrs = [self._cosine_base for _ in self.cosine.base_lrs]
            self.cosine.eta_min = self._eta_min
            self._iter = sd.get("_iter", 0)
            if self.warmup_iters > 0 and self._iter < self.warmup_iters:
                self._apply((self._iter + 1) / self.warmup_iters)
            elif not self.restarts and self.cosine.T_cur + 1 >= self.cosine.T_i:
                self._apply(self._eta_min / self._cosine_base)
            else:
                self._apply(self.cosine.get_last_lr()[0] / self._cosine_base)
            self._last_lr = [self.optimizer.param_groups[0]['lr']]

    def make_scheduler(opt):
        # torch's scheduler type-checks for a real Optimizer, so drive the cosine
        # from the AdamW half when Muon is in play.
        inner = opt.opts[0] if isinstance(opt, _MultiOptimizer) else opt
        return WarmupCosineScheduler(
            opt, warmup_iters=WARMUP_ITERS,
            T_0=50, T_mult=2,
            eta_min=cfg.learning_rate * 0.05,
            base_lr=cfg.learning_rate,
            cosine_on=inner,
            restarts=cfg.lr_restarts,
        )

    scheduler = make_scheduler(optimizer)
    buffer = ReplayBuffer(cfg.buffer_max)

    curriculum_winrate_history: List[float] = []
    lagged_pool = LaggedOpponentPool(max_snapshots=cfg.lag_opponent_pool_size)

    # Buffer lives in per-iteration chunks; legacy buffer.npz / buffer.pkl are
    # read only if there are no chunks, then migrated into one base chunk below.
    buffer_path     = os.path.join(cfg.checkpoint_dir, "buffer.npz")
    buffer_path_pkl = os.path.join(cfg.checkpoint_dir, "buffer.pkl")
    chunks_dir = buffer_io.chunk_dir(cfg.checkpoint_dir)
    load_path = buffer_path if os.path.exists(buffer_path) else (
        buffer_path_pkl if os.path.exists(buffer_path_pkl) else None)
    if buffer_io.list_chunks(chunks_dir):
        t_load = time.time()
        buffer.load_chunks(chunks_dir)
        print(f"📦 Загружен буфер: {len(buffer):,} позиций "
              f"({len(buffer_io.list_chunks(chunks_dir))} кусков, "
              f"{time.time() - t_load:.1f}s)\n")
        if load_path:
            print(f"   ⚠️  рядом лежит {os.path.basename(load_path)} — не читается, "
                  f"куски главнее\n")
        load_path = None
    if load_path:
        try:
            t_load = time.time()
            if load_path.endswith(".npz"):
                buffer.load_npz(load_path)
            else:
                with open(load_path, "rb") as f:
                    buffer.data, buffer._ptr, buffer._full = pickle.load(f)
                buffer.rebuild_val_arr()
            # _ptr / _full may come from a different max_size: trim the oldest.
            if len(buffer.data) > buffer.max_size:
                buffer.data = list(buffer.data[-buffer.max_size:])
                buffer._full = True
                buffer._ptr  = 0
            elif len(buffer.data) == buffer.max_size:
                buffer._full = True
                buffer._ptr  = buffer._ptr % buffer.max_size
            else:
                buffer._full = False
                buffer._ptr  = len(buffer.data) % buffer.max_size
            elapsed = time.time() - t_load
            kind = "npz" if load_path.endswith(".npz") else "pkl (legacy)"
            print(f"📦 Загружен буфер: {len(buffer):,} позиций "
                  f"({kind}, {elapsed:.1f}s)\n")
            # The whole loaded buffer as one base chunk, which is sorted
            # before any iteration. The old file is renamed, not deleted.
            if buffer.data and buffer_io.write_chunk(chunks_dir, 0, list(buffer.data),
                                                     base=True):
                os.replace(load_path, load_path + ".migrated")
                print(f"   → переведён в куски: {chunks_dir}/iter_000000_base.npz; "
                      f"старый файл — {os.path.basename(load_path)}.migrated\n")
        except Exception as e:
            print(f"⚠️  Не удалось загрузить буфер: {e}\n")

    if cfg.legal_policy_mask and len(buffer) > 0:
        coverage = float(np.count_nonzero(buffer._legal_n[:len(buffer)])) / len(buffer)
        if coverage == 0.0:
            print("⚠️  --legal-policy-mask включён, но в буфере нет legal_idx; "
                  "лосс останется старым full-7000")
        elif coverage < 1.0:
            print(f"⚠️  legal-mask покрывает {coverage:.1%} буфера; "
                  "старые строки используют full-7000 softmax")

    disk_latest = os.path.join(cfg.checkpoint_dir, "latest.pth")
    ram_latest = None
    if cfg.latest_dir:
        os.makedirs(cfg.latest_dir, exist_ok=True)
        ram_latest = _ram_latest_path(cfg)
    main_pid = os.getpid()

    def _flush_and_exit(signum, frame):
        # Forked helpers inherit the handler; only the trainer saves.
        if os.getpid() == main_pid:
            if ram_latest and os.path.exists(ram_latest):
                _copy_atomic(ram_latest, disk_latest, ".signal.tmp")
                print(f"\n  💾 {signal.Signals(signum).name}: latest.pth "
                      f"перенесён на диск", flush=True)
            # The archive accumulates meta in memory and writes it only in close(): without
            # this everything played since the start of the iteration was lost with the process.
            files, rows = archive_mod.close_open_writers()
            if files:
                print(f"  💾 архив дописан: {files} файл(ов), {rows:,} позиций",
                      flush=True)
        os._exit(128 + signum)
    signal.signal(signal.SIGTERM, _flush_and_exit)
    signal.signal(signal.SIGINT, _flush_and_exit)

    start_iter = 0
    ckpts = sorted([f for f in os.listdir(cfg.checkpoint_dir) if f.endswith(".pth")])
    _latest = disk_latest
    ckpts = [f for f in ckpts if not f.startswith("latest")]
    if ram_latest:
        # latest.pth lives in RAM and reaches disk only on a clean stop, so the
        # candidates are the RAM copy, the disk copy and the last numbered
        # checkpoint (chosen by iteration below). A RAM copy with nothing on
        # disk belongs to a run whose directory has been deleted: ignore it.
        archives = [f for f in ckpts if f.startswith("model_iter")]
        found = [p for p in [disk_latest] + [os.path.join(cfg.checkpoint_dir, f)
                                             for f in archives[-1:]]
                 if os.path.exists(p)]
        if found and os.path.exists(ram_latest):
            found.append(ram_latest)
        elif os.path.exists(ram_latest):
            print(f"⚠️  {ram_latest} есть, но в {cfg.checkpoint_dir} нет ни одного "
                  f"чекпоинта — считаю его чужим и начинаю с нуля\n")
        if found:
            # By iteration number, not by file date: slimmed copies of old
            # iterations (without the optimizer) get a fresh date when rewritten and
            # won the choice — training rolled back to them, losing Adam and EMA.
            def _rank(p):
                try:
                    c = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
                    return (int(c.get("iteration", -1)), "optimizer" in c,
                            os.path.getmtime(p))
                except Exception:
                    return (-1, False, 0.0)
            _latest = max(found, key=_rank)
            # The losing in-RAM copy would otherwise come back on the next start
            # and overwrite the rollback or the disk conversion in the signal handler.
            if os.path.exists(ram_latest) and _latest != ram_latest:
                os.replace(ram_latest, ram_latest + ".stale")
    if os.path.exists(_latest) or ckpts:
        path = _latest if os.path.exists(_latest) else os.path.join(cfg.checkpoint_dir, ckpts[-1])
        ckpt = torch.load(path, map_location=device, weights_only=False)

        saved_arch = ckpt.get("arch")
        current_arch = architecture_dict(
            net._orig_mod if hasattr(net, "_orig_mod") else net)
        mismatch = _check_arch_compatibility(
            saved_arch, current_arch, cfg.allow_arch_mismatch)
        if mismatch:
            detail = ", ".join(
                f"{k}: {v['saved']!r} -> {v['current']!r}"
                for k, v in mismatch.items())
            print(f"⚠️  Намеренное несовпадение архитектуры: {detail}")

        raw_sd = ckpt["model"]
        # Strip torch.compile / DataParallel prefixes
        raw_sd = {k.replace("_orig_mod.", "").replace("module.", ""): v
                  for k, v in raw_sd.items()}

        # Filter layers incompatible with WDL (old Linear(256,1) → new Linear(256,3))
        # value_head.6.weight shape: old (1,256), new (3,256)
        incompatible_keys = []
        target_sd = net._orig_mod.state_dict() if hasattr(net, "_orig_mod") else net.state_dict()
        for k, v in raw_sd.items():
            if k in target_sd and v.shape != target_sd[k].shape:
                incompatible_keys.append(k)
        for k in incompatible_keys:
            del raw_sd[k]

        if hasattr(net, "_orig_mod"):
            missing, unexpected = net._orig_mod.load_state_dict(raw_sd, strict=False)
        else:
            missing, unexpected = net.load_state_dict(raw_sd, strict=False)

        if incompatible_keys:
            print(f"✅ Веса загружены (слои {incompatible_keys} пропущены для адаптации)")
        if missing:
            print(f"   Инициализированы заново: {missing}")
        arch_mismatch = bool(incompatible_keys or missing or unexpected)

        # Load optimizer only if architecture is fully compatible.
        # On incompatibility (WDL transition or new DCA keys) — create optimizer
        # from scratch, otherwise dtype/parameter-group state can be wrong.
        if not arch_mismatch and not cfg.reset_optimizer and "optimizer" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
                print("✅ Оптимайзер загружен из чекпоинта")
            except Exception as e:
                print(f"⚠️  Оптимайзер не загружен ({e}), начинаем заново")
        else:
            reason = "--reset-optimizer" if cfg.reset_optimizer else "несовместимая архитектура"
            print(f"ℹ️  Оптимайзер инициализирован заново ({reason})")

        # LR override only if scheduler is reset or architecture is incompatible.
        # Otherwise we break the cosine cycle phase that expects the current LR.
        if cfg.reset_scheduler or arch_mismatch or "scheduler" not in ckpt:
            scheduler.reset()
            print("🔄 Scheduler сброшен (начинается новый косинусный цикл)\n")
        else:
            try:
                scheduler.load_state_dict(ckpt["scheduler"])
            except Exception as e:
                print(f"⚠️  Scheduler не загружен ({e}), используем свежий\n")
                scheduler.reset()

        # Load EMA if present, OR reset if --reset-ema flag is set
        if ema is not None and "ema" in ckpt:
            if cfg.reset_ema:
                # Re-initialize EMA from the current network (checkpoint saved by old
                # code with per-iteration EMA updates).
                src = net._orig_mod if hasattr(net, '_orig_mod') else net
                ema.shadow = {k: v.clone().detach() for k, v in src.state_dict().items()}
                print("🔄 EMA сброшен на текущие веса (--reset-ema)")
            else:
                try:
                    # From the loaded weights again: keys absent from the checkpoint shadow
                    # (a new head) would otherwise stay random.
                    ema = ModelEMA(net, decay=cfg.ema_decay)
                    ema.load_state_dict(ckpt["ema"])
                    print("✅ EMA загружен")
                except Exception as e:
                    print(f"⚠️  EMA не загружен: {e}")
        elif ema is not None:
            # No shadow in the checkpoint: the ModelEMA built earlier still holds
            # the random init, and self-play plays with the shadow.
            ema = ModelEMA(net, decay=cfg.ema_decay)
            print("🔄 В чекпоинте нет EMA — тень взята с загруженных весов")
        start_iter = ckpt.get("iteration", 0) + 1
        print(f"📂 Загружен чекпоинт: {path} (итерация {start_iter})")
        if cfg.curriculum_mode:
            cfg.fsf_nodes_current = ckpt.get("curriculum_fsf_nodes", cfg.fsf_nodes_current)
            legacy_level = cfg.curriculum_skill_min if cfg.fsf_nodes_current > 0 else None
            cfg.curriculum_skill_current = ckpt.get("curriculum_skill", legacy_level)
            curriculum_winrate_history = list(ckpt.get("curriculum_winrate_history", []))
            restored = ("Random" if cfg.curriculum_skill_current is None else
                        f"skill={cfg.curriculum_skill_current}")
            print(f"📚 Curriculum восстановлен: FSF {restored}  "
                  f"история={[f'{w:.0%}' for w in curriculum_winrate_history]}")

        # Buffer diagnostics at startup — immediately visible if buffer is compromised
        if len(buffer) > 0:
            stats = policy_diversity_stats(buffer.data)
            print_diversity(stats, prefix="   Буфер diversity")
            if stats.get('value_std', 1.0) < 0.05:
                print("   ⚠️  value_std < 0.05 — почти все value одинаковые!")
                print("   ⚠️  Рассмотри перезапуск с --reset-buffer\n")
            else:
                print()
            if cfg.qat and len(buffer) >= cfg.batch_size:
                import qat as qat_mod
                n_cb = min(cfg.qat_calib_batches, max(1, len(buffer) // cfg.batch_size))
                calib_batches = [buffer.collate_indices(
                    np.random.randint(0, len(buffer), size=cfg.batch_size), device
                )[0] for _ in range(n_cb)]
                raw_net = net._orig_mod if hasattr(net, "_orig_mod") else net
                qat_mod.calibrate_qat(raw_net, calib_batches)
                print(f"   QAT: откалибровано по {n_cb} батчам из буфера")

    # ── Distillation / pretrain on teacher buffer ─────────────────────────────
    # The buffer holds teacher data (policy = search target, value = outcome);
    # the new net is trained purely supervised on it before self-play.
    if cfg.pretrain_epochs > 0:
        if len(buffer) < cfg.batch_size * 10:
            print(f"⚠️  Буфер мал ({len(buffer):,}) для дистилляции — пропускаем pretrain.\n")
        else:
            print(f"\n🎓 Дистилляция: {cfg.pretrain_epochs} эпох supervised на буфере "
                  f"({len(buffer):,} позиций), без self-play")
            for pe in range(1, cfg.pretrain_epochs + 1):
                net.train()
                t0 = time.time()
                metrics = train_epoch(net, optimizer, buffer, cfg, device, 0, ema=ema)
                scheduler.step()
                lr = scheduler.get_last_lr()[0]
                print(f"  🎓 Эпоха {pe}/{cfg.pretrain_epochs} за {time.time()-t0:.1f}s | "
                      f"policy={metrics['policy_loss']:.4f} value={metrics['value_loss']:.4f} "
                      f"mlh={metrics['mlh_loss']:.4f} future={metrics.get('future_loss',0.0):.4f} "
                      f"total={metrics['loss']:.4f} lr={lr:.2e}")
            # Re-sync EMA to the distilled weights, else it lags as a random-init mix.
            if ema is not None:
                ema = ModelEMA(net, decay=cfg.ema_decay)
                print("  🔄 EMA ресинхронизирован на дистиллированные веса")
            # Save the distilled network
            model_to_save = net._orig_mod if hasattr(net, "_orig_mod") else net
            distill_ckpt = {
                "iteration": start_iter,
                **_arch_metadata(model_to_save),
                "model": model_to_save.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "metrics": metrics,
                "curriculum_fsf_nodes": cfg.fsf_nodes_current,
                "curriculum_skill": cfg.curriculum_skill_current,
                "curriculum_winrate_history": list(curriculum_winrate_history),
            }
            if ema is not None:
                distill_ckpt["ema"] = ema.state_dict()
            torch.save(distill_ckpt, os.path.join(cfg.checkpoint_dir, "distilled.pth"))
            torch.save(distill_ckpt, os.path.join(cfg.checkpoint_dir, "latest.pth"))
            print(f"  💾 distilled.pth + latest.pth — дистилляция завершена.\n")
            if cfg.pretrain_only:
                print("✅ pretrain_only: выходим. Перезапусти без --pretrain-epochs "
                      "для перехода в self-play.\n")
                return

    kl_anchor_net = None
    if cfg.kl_anchor and cfg.kl_anchor_weight > 0.0:
        anchor_ckpt = torch.load(cfg.kl_anchor, map_location=device, weights_only=False)
        anchor_sd = anchor_ckpt.get("model", anchor_ckpt)
        kl_anchor_net, anchor_sd = build_net_from_state_dict(anchor_sd)
        kl_anchor_net = kl_anchor_net.to(device)
        kl_anchor_net.load_state_dict(anchor_sd, strict=True)
        kl_anchor_net.eval()
        for p in kl_anchor_net.parameters():
            p.requires_grad_(False)
        print(f"⚓ KL-якорь (Kickstarting): {cfg.kl_anchor} | weight={cfg.kl_anchor_weight:.3f}"
              + (f" → {cfg.kl_anchor_min_weight:.3f} за {cfg.kl_anchor_decay_iters} итер."
                 if cfg.kl_anchor_decay_iters > 0 else " (const)") + "\n")

    # Baseline temperature the entropy controller relaxes back toward (see below).
    base_temperature = cfg.temperature
    last_iter = (start_iter + cfg.max_iters) if cfg.max_iters > 0 else 100_000
    selfplay_mcts = None

    def _get_selfplay_mcts():
        nonlocal selfplay_mcts
        if selfplay_mcts is None:
            selfplay_mcts = _make_mcts(net, cfg, device, cfg.mcts_batch, add_dirichlet=True)
        else:
            selfplay_mcts.sync_weights(net)
        return selfplay_mcts

    for iteration in range(start_iter, last_iter):
        iter_start = time.time()

        # ── Self-play / Curriculum ────────────────────────────────────────────
        sp_start = time.time()
        # Until ema_start_iter self-play uses the live net (early EMA is a mix with
        # random weights); the EMA itself is updated every step regardless.
        use_ema_now = ema is not None and iteration >= cfg.ema_start_iter
        saved_state = None
        games_this_iter = cfg.games_per_iter
        try:
            if use_ema_now:
                saved_state = {k: v.clone() for k, v in (net._orig_mod if hasattr(net, '_orig_mod') else net).state_dict().items()
                               if v.dtype.is_floating_point}
                ema.apply_to(net)
            elif ema is None:
                pass  # no EMA configured
            else:
                print(f"  ℹ️  EMA отложен до iter {cfg.ema_start_iter} (сейчас {iteration}), используется live NN")

            fsf_path = cfg.fsf_path
            fsf_enabled = bool(fsf_path and os.path.exists(fsf_path))

            # Book games are subtracted from the self-play budget so the data volume
            # per iteration does not grow; `games_per_iter` is restored after them.
            games_this_iter = cfg.games_per_iter
            book_games = 0
            book_openings = []
            book_engine = shutil.which(cfg.book_fsf_path) if cfg.book_fsf_path else ""
            if not book_engine and cfg.book_fsf_path and os.path.isfile(cfg.book_fsf_path):
                book_engine = os.path.abspath(cfg.book_fsf_path)
            if cfg.book_path and cfg.book_fraction > 0 and book_engine:
                book_games = int(games_this_iter * cfg.book_fraction)
                if book_games:
                    book_openings = _load_book_openings(cfg, book_games)
                if book_openings:
                    cfg.games_per_iter = games_this_iter - book_games
                    print(f"[Iter {iteration}] 📖 {book_games} партий от книжных стартов "
                          f"против движка ({cfg.book_fsf_nodes} узлов), сеть за худшую сторону")
                else:
                    # No usable lines means no reservation: do not silently lose a
                    # fraction of this iteration's self-play games.
                    book_games = 0

            if cfg.curriculum_mode and not fsf_enabled:
                print(f"[Iter {iteration}] ⚠️  --curriculum требует --fsf-path, переходим в self-play")

            if fsf_enabled and cfg.curriculum_mode:
                # ── Curriculum: adaptive FSF as main teacher ──────────────────────
                sp_count  = int(cfg.games_per_iter * cfg.curriculum_self_play_ratio)
                fsf_count = cfg.games_per_iter - sp_count
                skill = cfg.curriculum_skill_current
                opp_lbl = "Random" if skill is None else f"FSF skill={skill}"
                print(f"[Iter {iteration}] 📚 Curriculum | {opp_lbl}"
                      f"  self={sp_count}  fsf={fsf_count}")
                samples = []
                if sp_count > 0:
                    # Split self-play into pure (vs current) + lagged (vs old checkpoint)
                    has_lagged = cfg.lag_opponent_ratio > 0 and len(lagged_pool) > 0
                    lag_count  = int(sp_count * cfg.lag_opponent_ratio) if has_lagged else 0
                    pure_sp    = sp_count - lag_count

                    if pure_sp > 0:
                        orig_games = cfg.games_per_iter
                        cfg.games_per_iter = pure_sp
                        try:
                            net.eval()
                            with torch.inference_mode():
                                samples = generate_games(net, cfg, device, iteration,
                                                         mcts=_get_selfplay_mcts())
                        finally:
                            cfg.games_per_iter = orig_games

                    if lag_count > 0:
                        lag_snap = lagged_pool.sample()
                        if lag_snap is not None:
                            lag_iter, lag_sd = lag_snap
                            print(f"  ⚔️  Lagged {lag_count} игр vs iter-{lag_iter} чекпоинт "
                                  f"({cfg.lag_opponent_sims} sims)...")
                            net.eval()
                            with torch.inference_mode():
                                lag_samps, lw, ld, ll = generate_lagged_games(
                                    net, lag_sd, cfg, device, lag_count, cfg.lag_opponent_sims)
                            samples = samples + lag_samps
                net.eval()
                with torch.inference_mode():
                    fsf_samples, fsf_w, fsf_d, fsf_l = generate_fsf_games(
                        net, device, cfg,
                        num_games=fsf_count, fsf_path=fsf_path,
                        fsf_nodes=(0 if skill is None else cfg.fsf_nodes),
                        mcts_sims=cfg.fsf_mcts_sims,
                        fsf_skill=skill, fsf_elo=None,
                    )
                samples = samples + fsf_samples
                total_fsf = fsf_w + fsf_d + fsf_l
                if total_fsf > 0:
                    wr = (fsf_w + 0.5 * fsf_d) / total_fsf
                    curriculum_winrate_history.append(wr)
                    window = curriculum_winrate_history[-cfg.curriculum_window:]
                    print(f"  📊 FSF winrate: {wr:.1%}  "
                          f"окно [{', '.join(f'{w:.0%}' for w in window)}]")
                    if len(curriculum_winrate_history) >= cfg.curriculum_window:
                        avg_wr = float(np.mean(window))
                        def _skill_label(s): return "Random" if s is None else f"Skill-{s}"
                        if avg_wr > cfg.curriculum_promote_threshold:
                            old = cfg.curriculum_skill_current
                            _advance_curriculum_skill(cfg, promote=True)
                            curriculum_winrate_history.clear()
                            print(f"  📈 Повышение: {_skill_label(old)} → "
                                  f"{_skill_label(cfg.curriculum_skill_current)} (avg={avg_wr:.1%})")
                        elif avg_wr < cfg.curriculum_demote_threshold:
                            old = cfg.curriculum_skill_current
                            _advance_curriculum_skill(cfg, promote=False)
                            curriculum_winrate_history.clear()
                            print(f"  📉 Снижение: {_skill_label(old)} → "
                                  f"{_skill_label(cfg.curriculum_skill_current)} (avg={avg_wr:.1%})")

            elif fsf_enabled:
                # ── Original FSF schedule ─────────────────────────────────────────
                print(f"[Iter {iteration}] ⚙️  Self-play: {cfg.games_per_iter} игр...")
                self_games_n, fsf_games_n, _ = get_fsf_schedule(iteration, cfg.games_per_iter)
                phase = ("🔴 FSF-heavy" if iteration < 30
                         else "🟡 FSF-fade" if iteration < 50 else "🟢 self-only")
                print(f"  {phase} | self={self_games_n}"
                      + (f" + fsf={fsf_games_n}" if fsf_games_n else ""))
                orig_games = cfg.games_per_iter
                cfg.games_per_iter = self_games_n
                try:
                    net.eval()
                    with torch.inference_mode():
                        samples = generate_games(net, cfg, device, iteration,
                                                 mcts=_get_selfplay_mcts())
                finally:
                    cfg.games_per_iter = orig_games
                if fsf_games_n > 0:
                    print(f"  ⚔️  FSF: {fsf_games_n} игр vs Stockfish ({cfg.fsf_nodes} nodes)...")
                    net.eval()
                    with torch.inference_mode():
                        fsf_r = generate_fsf_games(
                            net, device, cfg,
                            num_games=fsf_games_n, fsf_path=fsf_path,
                            fsf_nodes=cfg.fsf_nodes, mcts_sims=cfg.fsf_mcts_sims,
                        )
                    samples = samples + fsf_r[0]

            else:
                # ── Self-play only ────────────────────────────────────────────────
                print(f"[Iter {iteration}] ⚙️  Self-play: {cfg.games_per_iter} игр...")
                net.eval()
                with torch.inference_mode():
                    samples = generate_games(net, cfg, device, iteration,
                                             mcts=_get_selfplay_mcts())

            # Book games come after the branches: there are three branches, any may be chosen.
            # Its own path to the engine (`book_fsf_path`), so the `--fsf-path` mode is not enabled.
            if book_games:
                net.eval()
                with torch.inference_mode():
                    bs, _, _, _ = generate_fsf_games(
                        net, device, cfg, book_games, book_engine,
                        cfg.book_fsf_nodes, mcts_sims=cfg.simulations,
                        openings=book_openings,
                        nn_side_fixed=1,      # the network takes Black — the worse side
                        value_alpha=0.0)      # engine evaluations must NOT go into the labels
                samples.extend(bs)
        finally:
            cfg.games_per_iter = games_this_iter
            # External engines and generators can fail mid-iteration; neither EMA
            # weights nor a temporary game budget may leak into training/resume.
            if saved_state is not None:
                (net._orig_mod if hasattr(net, '_orig_mod') else net).load_state_dict(
                    saved_state, strict=False)
        buffer.push(samples)
        # We write only the new positions (~145 MB per ~6.5k), not the whole buffer
        # (4.5 GB per 200k, 22 GB per 1M) — that is what lc0 does.
        try:
            t_save = time.time()
            if buffer_io.write_chunk(chunks_dir, iteration, samples):
                gone = buffer_io.evict(chunks_dir, buffer.max_size)
                print(f"  💾 Кусок буфера iter {iteration}: {len(samples):,} позиций, "
                      f"{time.time() - t_save:.1f}s"
                      + (f", удалено старых кусков: {gone}" if gone else ""))
        except Exception as e:
            print(f"  ⚠️  Не удалось записать кусок буфера: {e}")

        sp_time = time.time() - sp_start
        print(f"  ✅ {len(samples):,} позиций за {sp_time:.1f}s "
              f"({cfg.games_per_iter / sp_time:.2f} игр/с, "
              f"{len(samples) / sp_time:.0f} поз/с)")
        print(f"  Буфер: {len(buffer):,} позиций")

        # Fresh data diagnostics
        stats = policy_diversity_stats(samples)
        print_diversity(stats)
        visit_ent = getattr(cfg, "_last_visit_entropy", None)
        if cfg.policy_target_mode == "gumbel" and visit_ent is not None:
            print(f"  🎯 Энтропия визитов (выбор хода): {visit_ent:.3f} nats "
                  f"(Gumbel-цель: {stats.get('entropy_mean', 0.0):.3f} nats)")

        # Temperature control by move-selection (visit) entropy (nats; normal ~1.5-4.0):
        # raise on low entropy, relax back toward the configured baseline on healthy
        # batches (the old one-way decay left temperature stuck near the 2.5 cap).
        entropy = visit_ent if (cfg.policy_target_mode == "gumbel" and visit_ent is not None) else stats.get('entropy_mean', 2.0)
        if cfg.entropy_temp_ctrl:
            if entropy < 1.0:
                cfg.temperature = min(cfg.temperature * 1.25, 2.5)
                print(f"  ⚠️  entropy={entropy:.3f} < 1.0 → temperature→{cfg.temperature:.2f}")
            elif entropy < 1.6:
                cfg.temperature = min(cfg.temperature * 1.10, 2.0)
                print(f"  ⚡ entropy={entropy:.3f} < 1.6 → temperature→{cfg.temperature:.2f}")
            elif abs(cfg.temperature - base_temperature) > 1e-3:
                # healthy entropy → pull 25% back toward baseline each iteration
                cfg.temperature += (base_temperature - cfg.temperature) * 0.25
                if abs(cfg.temperature - base_temperature) < 1e-3:
                    cfg.temperature = base_temperature
                print(f"  🌡️  entropy={entropy:.3f} ok → temperature→{cfg.temperature:.2f} "
                      f"(→ baseline {base_temperature:.2f})")
        print()

        # ── Training ─────────────────────────────────────────────────────────
        if len(buffer) < cfg.buffer_min_to_train:
            print(f"  ⏳ Мало данных ({len(buffer):,} < {cfg.buffer_min_to_train:,}), "
                  f"пропускаем тренировку\n")
            continue

        net.train()

        # Release the video-memory cache at the phase boundary: in self-play batch shapes
        # jump around, the allocator hoards small blocks, while training needs large contiguous ones.
        # (project_vram_384ch).
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"  🏋️  Тренировка (до {cfg.train_steps} шагов, ≤1 эпохи)...")
        train_start = time.time()
        # EMA is updated INSIDE train_epoch after each step (correct per-step semantics).
        metrics = train_epoch(net, optimizer, buffer, cfg, device, iteration,
                              ema=ema, kl_anchor_net=kl_anchor_net)
        train_time = time.time() - train_start
        if torch.cuda.is_available():
            torch.cuda.empty_cache()      # and back, before the next self-play

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # Collapse detector (--force-save bypasses the check)
        collapsed = metrics['policy_loss'] < cfg.collapse_threshold and not cfg.force_save
        collapse_warn = "  ⚠️  КОЛЛАПС ПОЛИТИКИ — чекпоинт не сохранён!" if collapsed else ""

        print(f"\n  ✅ Тренировка за {train_time:.1f}s ({metrics['steps']} шагов)")
        print(f"     policy_loss = {metrics['policy_loss']:.4f}{collapse_warn}")
        print(f"     value_loss  = {metrics['value_loss']:.4f}")
        print(f"     mlh_loss    = {metrics['mlh_loss']:.4f}")
        print(f"     future_loss = {metrics.get('future_loss', 0.0):.4f}")
        print(f"     total_loss  = {metrics['loss']:.4f}")
        print(f"     lr          = {current_lr:.2e}")
        d_mean, d_old = buffer.draw_stats()
        warn = "  ⚠️  выше 7 — заучивание" if d_old > 7.0 else ""
        print(f"     проходов    = {d_mean:.2f} в среднем, {d_old:.2f} у старейших 5%{warn}")

        if collapsed:
            print(f"\n  ⚠️  Рекомендация: перезапустить с --reset-buffer --reset-scheduler\n")

        iter_time = time.time() - iter_start
        print(f"\n  ⏱️  Итерация {iteration}: {iter_time:.1f}s total "
              f"(self-play {sp_time:.1f}s + train {train_time:.1f}s)\n")

        # ── Checkpoint ───────────────────────────────────────────────────────
        if not collapsed:
            # Save snapshot for lagged pool AFTER training (carries knowledge from this iteration)
            lagged_pool.maybe_save(net, iteration, cfg.lag_opponent_interval)

            model_to_save = net._orig_mod if hasattr(net, "_orig_mod") else net
            ckpt_data = {
                "iteration": iteration,
                **_arch_metadata(model_to_save),
                "model": model_to_save.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "metrics": metrics,
                "curriculum_fsf_nodes": cfg.fsf_nodes_current,
                "curriculum_skill": cfg.curriculum_skill_current,
                "curriculum_winrate_history": list(curriculum_winrate_history),
            }
            if ema is not None:
                ckpt_data["ema"] = ema.state_dict()
            # latest.pth — the resume point, overwritten each iteration.
            _save_atomic(ckpt_data, ram_latest or disk_latest)
            print(f"  💾 latest.pth (iter {iteration})"
                  + (f" → {cfg.latest_dir}" if ram_latest else ""))

            # Numbered archive checkpoint every save_every iterations
            if iteration % cfg.save_every == 0:
                path = os.path.join(cfg.checkpoint_dir, f"model_iter{iteration:05d}.pth")
                _save_atomic(ckpt_data, path)
                print(f"  💾 {os.path.basename(path)}")

    if ram_latest and os.path.exists(ram_latest):
        _copy_atomic(ram_latest, disk_latest)
        print(f"  💾 latest.pth перенесён на диск (конец прогона)")



# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Capablanca Chess AlphaZero Training")
    parser.add_argument("--channels",           type=int,   default=64)
    parser.add_argument("--res-blocks",          type=int,   default=5)
    parser.add_argument("--transformer-blocks", type=int,   default=2,
                        help="Кол-во transformer encoder блоков с RPB ПОСЛЕ ResNet tower. "
                             "0 = чистый ResNet (для совместимости со старыми чекпоинтами).")
    parser.add_argument("--transformer-heads",  type=int,   default=8,
                        help="Кол-во attention heads. Должно делить --channels.")
    parser.add_argument("--no-mlh",             dest="enable_mlh", action="store_false",
                        default=True, help="Отключить Moves-Left-Head.")
    parser.add_argument("--no-future",          dest="enable_future", action="store_false",
                        default=True, help="Отключить Future Move Head.")
    parser.add_argument("--no-qkv-bias", dest="qkv_bias", action="store_false",
                        default=True,
                        help="BT5: убрать bias из QKV-проекций (~5%% быстрее inference, "
                             "без потерь качества). НЕ совместимо со старыми чекпоинтами — "
                             "включать только при дистилляции в новую архитектуру.")
    parser.add_argument("--rmsnorm", dest="use_rmsnorm", action="store_true",
                        default=False,
                        help="BT5: использовать RMSNorm вместо LayerNorm (без centering и bias). "
                             "Парная фича с --no-qkv-bias.")
    parser.add_argument("--qk-norm", action="store_true",
                        help="RMSNorm на Q и K перед скалярным произведением "
                             "(Gemma 2 / ViT-22B). Стабилизирует attention при большом lr.")
    parser.add_argument("--gated-attention", action="store_true",
                        help="Per-head sigmoid gate after SDPA (Gated Attention, NeurIPS 2025).")
    parser.add_argument("--swiglu", action="store_true",
                        help="Gated FFN (SwiGLU) вместо Linear→Mish→Linear при том же "
                             "числе параметров.")
    parser.add_argument("--ffn-mult", type=int, default=2,
                        help="Множитель FFN в трансформерных блоках. По "
                             "умолчанию 2 (hidden = d*2*2/3 = 341 при 256d) — "
                             "мало; lc0 держит около 4.")
    parser.add_argument("--restricted-policy", action="store_true",
                        help="Policy-голова только на 2672 геометрически "
                             "достижимых индекса вместо 7000. Остальные 4328 "
                             "строк умеют лишь выдавать -inf: 11.1M мёртвых "
                             "параметров (model.reachable_policy_indices).")
    parser.add_argument("--abs-pos-embed", action="store_true",
                        help="Абсолютный позиционный эмбеддинг 80×C на токенах "
                             "перед трансформером (в attention только "
                             "ОТНОСИТЕЛЬНЫЙ bias, абсолютной позиции нет).")
    parser.add_argument("--wide-value", action="store_true",
                        help="Value-голова 32ch→512 вместо 8ch→256. 0.17M на "
                             "сети в 28M — узкое место, и именно value ломалась "
                             "при прошлых дистилляциях.")
    parser.add_argument("--smolgen", type=int, default=0, metavar="N",
                        help="Smolgen (lc0 BT2+): смещения внимания, зависящие от "
                             "позиции; N — размер порождающего вектора (128 разумно). "
                             "0 = выключен. Офлайн-замер 13.09 выигрыша не показал")
    parser.add_argument("--attn-policy", action="store_true",
                        help="Билинейная policy-голова from→to вместо Linear(C*80, 7000). "
                             "17.9M → 0.18M параметров на голову (и столько же на future).")
    parser.add_argument("--registers", type=int, default=0,
                        help="Сколько register-токенов добавить к 80 клеточным (0 = выкл).")
    parser.add_argument("--value-residual", action="store_true",
                        help="ResFormer: подмешивать value первого блока во все "
                             "последующие. Лечит value-state drain в глубоких слоях.")
    parser.add_argument("--hyper-streams", type=int, default=0,
                        help="mHC (DeepSeek): расширить residual-поток до N параллельных "
                             "потоков, матрица смешивания проецируется на многогранник "
                             "Биркгофа через Синкхорна. 0=выкл, 4=как в статье. "
                             "При инициализации численно тождественно обычному residual.")
    parser.add_argument("--dca-k", type=int, default=0,
                        help="DeepCrossAttention: хранить вход, сумму промежуточных и последние k "
                             "выходов transformer-блоков. 0=выкл, 1-2=рекомендуемый эксперимент.")
    parser.add_argument("--res-block-type", choices=["default", "bottleneck"],
                        default="default",
                        help="Residual trunk: текущие блоки или nested 1x1/3x3/3x3/1x1 bottleneck")
    parser.add_argument("--global-pool-interval", type=int, default=0,
                        help="Добавлять pooled channel-mixing каждый N ResBlock (0=выключено)")
    parser.add_argument("--res-branch-zero-init", action="store_true",
                        help="Обнулять последнюю GN в residual-ветке при инициализации")
    parser.add_argument("--smolgen-mode", choices=["dense", "reachable", "lowrank"],
                        default="dense")
    parser.add_argument("--ray-scan", action="store_true")
    parser.add_argument("--attn-value-head", action="store_true")
    parser.add_argument("--kv-heads", type=int, default=0)
    parser.add_argument("--ffn-mult-schedule", choices=["", "pyramid"], default="")
    parser.add_argument("--interleave-conv", action="store_true")
    parser.add_argument("--loop-blocks", type=int, default=0)
    parser.add_argument("--early-exit-layer", type=int, default=0)
    parser.add_argument("--attack-head", action="store_true")
    parser.add_argument("--hl-gauss-value", action="store_true")
    parser.add_argument("--q-head", action="store_true")
    parser.add_argument("--canon-layers", action="store_true")
    parser.add_argument("--optimistic-policy", action="store_true")
    parser.add_argument("--value-error-head", action="store_true")
    parser.add_argument("--mtp-head", action="store_true")
    parser.add_argument("--los-bias", action="store_true",
                        help="Exact 4-channel LOS/X-ray geometry bias added to transformer attention")
    parser.add_argument("--mtp-loss-weight", type=float, default=0.20)
    parser.add_argument("--policy-optimism", type=float, default=0.0)
    parser.add_argument("--spectral-clip-every", type=int, default=0)
    parser.add_argument("--spectral-max-ratio", type=float, default=2.5)
    parser.add_argument("--blunder-replay-alpha", type=float, default=0.0)
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw",
                        help="muon: ортогонализация моментума для 2D-весов, AdamW для "
                             "остального. Меньше состояния оптимизатора и обычно быстрее "
                             "сходится на трансформерах.")
    parser.add_argument("--muon-lr", type=float, default=2e-2,
                        help="LR для Muon-групп (другая шкала, чем у AdamW; default 2e-2)")
    parser.add_argument("--piece-embed-dim", type=int, default=0,
                        help="BT3 trick: per-square Linear(16 → N) от plane piece-планов, "
                             "конкатенируется к input. 0 = выключено. 32 — рекомендуемое значение. "
                             "Только при тренировке новой архитектуры (ломает старые чекпоинты).")
    parser.add_argument("--simulations",         type=int,   default=100,
                        help="Полные симуляции (для PCR — больше fast_simulations, обучается на этих позициях)")
    parser.add_argument("--fast-simulations",     type=int,   default=80,
                        help="Симуляций на быстрых ходах playout cap (default: 80, меньше simulations)")
    parser.add_argument("--fast-sim-fraction",    type=float, default=0.75,
                        help="Доля ходов с быстрым поиском (0.75 = 75 пр. быстрых, 25 пр. полных)")
    parser.add_argument("--c-puct", type=float, default=1.745,
                        help="Базовый CPuct в Rust MCTS для всех генераторов (default: 1.745)")
    parser.add_argument("--no-playout-cap",       dest="playout_cap_train_only_full",
                        action="store_false", default=True,
                        help="Отключить playout cap (учить на всех позициях)")
    parser.add_argument("--games",               type=int,   default=128)
    parser.add_argument("--mcts-batch",          type=int,   default=128)
    parser.add_argument("--selfplay-groups",     type=int,   default=1,
                        help="групп партий по --mcts-batch: конвейер CPU↔GPU в самоигре")
    parser.add_argument("--opening-plies",        type=int,   default=0,
                        help="Форсировать первые N полуходов полным перебором: "
                             "партия k играет k-ю линию. 0 = выключено")
    parser.add_argument("--random-plies",         type=int,   default=0,
                        help="Случайных полуходов сразу после переборных")
    parser.add_argument("--random-plies-fraction", type=float, default=0.5,
                        help="Доля партий, получающих случайные полуходы")
    parser.add_argument("--archive-restart-fraction", type=float, default=0.0,
                        help="RGSC: доля новых партий со стартом из архива (0=выкл).")
    parser.add_argument("--archive-restart-pool", type=str, default="",
                        help="JSON-пул стартовых позиций для RGSC (см. build_restart_pool.py).")
    parser.add_argument("--timeout-search-target", action="store_true",
                        help="Ply-cap value target: при лимите ходов оценивать конечную позицию поиском.")
    parser.add_argument("--timeout-search-sims", type=int, default=200,
                        help="Симуляций на оценку конечной позиции при --timeout-search-target.")
    parser.add_argument("--search-seed",          type=int,   default=-1,
                        help="Зерно Rust-поиска. Без него самоигра невоспроизводима "
                             "и A/B невозможен. -1 = как раньше, от часов")
    parser.add_argument("--temperature",          type=float, default=1.0,
                        help="Температура выборки хода (tau) в первые --temperature-moves ходов")
    parser.add_argument("--temperature-late",     type=float, default=0.0,
                        help="Температура после --temperature-moves (0.5=мягкий argmax, 0=жадный)")
    parser.add_argument("--opponent-temperature", type=float, default=0.8,
                        help="Температура выборки из root policy в FSF/lagged партиях")
    parser.add_argument("--temperature-moves",    type=int,   default=50,
                        help="Ходов с высокой температурой")
    parser.add_argument("--no-entropy-temp-ctrl", dest="entropy_temp_ctrl",
                        action="store_false", default=True,
                        help="Отключить автоповышение temperature при низкой энтропии визитов.")
    parser.add_argument("--mcts-parallel-sims", type=int, default=8,
                        help="Листьев за шаг MCTS. ceil(--simulations/это) = число "
                             "ПОСЛЕДОВАТЕЛЬНЫХ раундов PUCT; держать >= 12, иначе "
                             "virtual loss размазывает визиты и цель обучения "
                             "вырождается в равномерную "
                             "(docs/experiments/policy_target_collapse.md). Было 32.")
    parser.add_argument("--compile-inference", type=str, default=None,
                        choices=[None, "default", "reduce-overhead", "max-autotune"],
                        help="torch.compile mode для inference (selfplay). None=off. "
                             "'default'=безопасный +15-25%%. 'reduce-overhead'=CUDA graphs +30-50%%. "
                             "'max-autotune'=макс. speedup но warmup 1-2 мин.")
    parser.add_argument("--kld-threshold", type=float, default=5e-3,
                        help="KLD-early-exit per-visit gain порог. Меньше = строже. "
                             "Реалистичный диапазон 1e-3..1e-2 для 100-400 sims. 0=disable.")
    parser.add_argument("--kld-check-every", type=int, default=2,
                        help="Проверять KL каждые N parallel-steps MCTS.")
    parser.add_argument("--kld-min-sims-frac", type=float, default=0.30,
                        help="Минимум доли sims перед early-exit (0.30 = 30%%).")
    parser.add_argument("--no-kld", dest="kld_enabled", action="store_false",
                        help="Отключить KLD-early-exit.")
    parser.set_defaults(kld_enabled=True)
    parser.add_argument("--batch-size",          type=int,   default=512)
    parser.add_argument("--train-steps",         type=int,   default=200)
    parser.add_argument("--min-train-steps",     type=int,   default=20)
    parser.add_argument("--buffer-min-to-train", type=int,   default=10_000)
    parser.add_argument("--lr",                  type=float, default=2e-4)
    parser.add_argument("--device",              type=str,   default="cuda")
    parser.add_argument("--checkpoint-dir",      type=str,   default="checkpoints")
    parser.add_argument("--save-every",          type=int,   default=5)
    parser.add_argument("--latest-dir",          type=str,   default=None,
                        help="Каталог в памяти (например /tmp) для latest.pth: на диск "
                             "идут только чекпоинты --save-every и копия latest.pth "
                             "при остановке (SIGTERM/Ctrl+C) и в конце прогона")
    parser.add_argument("--seed",                type=int,   default=-1,
                        help="Сид torch/numpy (-1 = не трогать). Нужен для абляций.")
    parser.add_argument("--max-iters",           type=int,   default=0,
                        help="Остановиться после N итераций (0 = бесконечно). "
                             "Нужно для контролируемых A/B-прогонов.")
    parser.add_argument("--log-every",           type=int,   default=50,
                        help="Печатать средние лоссы каждые N шагов тренировки")
    parser.add_argument("--value-loss-weight",   type=float, default=1.0)
    parser.add_argument("--value-q-weight",      type=float, default=0.0,
                        help="Blend MCTS root value into the value target "
                             "(KataGo/LC0): v=(1-w)*z + w*Q, full WDL with search D. "
                             "0=pure game outcome (legacy), ~0.5=KataGo-style.")
    parser.add_argument("--no-value-balance",    action="store_true",
                        help="Train on the natural outcome distribution instead of "
                             "rebalancing each batch to 33/33/33 W/D/L.")
    parser.add_argument("--policy-surprise-alpha", type=float, default=0.0,
                        help="KataGo policy surprise weighting (0=off, 0.5=50%% uniform + 50%% KL/mean(KL)).")
    parser.add_argument("--forced-playouts-k",   type=float, default=0.0,
                        help="KataGo Forced Playouts & Policy Target Pruning k (0=off, 2.0=default).")
    parser.add_argument("--rust-eval-cache",     type=int,   default=0,
                        help="In-Rust Zobrist NN eval cache size (0=off, e.g. 65536).")
    parser.add_argument("--kl-anchor",           type=str,   default=None,
                        help="Kickstarting KL anchor checkpoint path (distilled reference).")
    parser.add_argument("--kl-anchor-weight",    type=float, default=0.0,
                        help="Kickstarting KL loss weight (0=off, e.g. 0.15).")
    parser.add_argument("--kl-anchor-min-weight", type=float, default=0.02,
                        help="Minimum Kickstarting KL weight after linear decay.")
    parser.add_argument("--kl-anchor-decay-iters", type=int, default=0,
                        help="Iterations to decay KL anchor weight (0=constant).")
    parser.add_argument("--policy-target",       choices=["visits", "gumbel"],
                        default="visits",
                        help="Policy training target: 'visits' (legacy visit-count "
                             "distribution) or 'gumbel' (completed-Q improved policy, "
                             "stronger at low sim counts). Move selection is unchanged.")
    parser.add_argument("--gumbel-maxvisit-init", type=float, default=50.0,
                        help="Gumbel sigma offset maxvisit_init (mctx default 50.0).")
    parser.add_argument("--gumbel-value-scale",   type=float, default=0.1,
                        help="Gumbel sigma scale factor value_scale (mctx default 0.1).")
    parser.add_argument("--legal-policy-mask", action="store_true",
                        help="Маскировать policy-logits легальными ходами образца при обучении")
    parser.add_argument("--adjudicate",          action="store_true",
                        help="End clearly-decided games early (material ≥8, ≥20 ply "
                             "quiet, ≥15 moves) — saves timeout-tail compute.")
    parser.add_argument("--adjudicate-q-gate",   type=float, default=0.5,
                        help="Require the net's root value to confirm adjudication "
                             "(root_Q·verdict ≥ gate). 0 = material-only. Default 0.5.")
    parser.add_argument("--rep-search-perslot",  action="store_true",
                        help="Use per-slot repetition planes during search (align "
                             "with the training-side encoding).")
    parser.add_argument("--dirichlet-eps", type=float, default=0.35,
                        help="Доля Dirichlet-шума в приорах корня (0..1, default: 0.35)")
    parser.add_argument("--mlh-loss-weight",     type=float, default=0.1,
                        help="LC0 MLH loss weight (default: 0.1)")
    parser.add_argument("--future-loss-weight",  type=float, default=0.15,
                        help="Future move head loss weight (default: 0.15)")
    parser.add_argument("--pretrain-epochs",     type=int,   default=0,
                        help="Дистилляция: N эпох supervised на teacher-буфере перед self-play. 0=выкл.")
    parser.add_argument("--pretrain-only",       action="store_true",
                        help="Выйти сразу после дистилляции (не входить в self-play цикл)")
    parser.add_argument("--reset-scheduler",     action="store_true",
                        help="Пересоздать LR scheduler при загрузке чекпоинта")
    parser.add_argument("--reset-optimizer",    action="store_true",
                        help="Не загружать состояние оптимизатора из чекпоинта")
    parser.add_argument("--allow-arch-mismatch", action="store_true",
                        help="Разрешить намеренный warm start с другой архитектурой для A/B")
    parser.add_argument("--reset-buffer",        action="store_true",
                        help="Очистить replay buffer при старте")
    parser.add_argument("--collapse-threshold",  type=float, default=0.01)
    parser.add_argument("--no-ema",              dest="use_ema", action="store_false",
                        default=True, help="Отключить EMA для self-play (по умолчанию включён)")
    parser.add_argument("--ema-decay",           type=float, default=0.0,
                        help="Распад EMA на шаг. По умолчанию 0 — вывести из "
                             "--ema-window-iters и --train-steps, чтобы окно не "
                             "зависело от числа шагов на итерацию.")
    parser.add_argument("--ema-window-iters",    type=float, default=10.0,
                        help="Окно EMA в итерациях (default: 10). "
                             "decay = 1 - 1/(окно × train_steps).")
    parser.add_argument("--ema-start-iter",      type=int,   default=10,
                        help="Не использовать EMA для self-play до этой итерации (default: 10)")
    parser.add_argument("--reset-ema",            action="store_true",
                        help="Сбросить EMA веса из чекпоинта (= скопировать из текущей сети). "
                             "Нужно если EMA испорчен (например, чекпоинт из старой версии где EMA "
                             "обновлялся раз в итерацию вместо per-step).")
    parser.add_argument("--resign-threshold",      type=float, default=-0.95,
                        help="Финальный порог сдачи (default: -0.95)")
    parser.add_argument("--archive-dir",           type=str,
                        default=os.path.join(_THIS_DIR, "archive"),
                        help="Каталог полного архива самоигры (все позиции, включая "
                             "быстрые, + свойства партий для выборок). По умолчанию: "
                             "python_src/archive; передайте '' чтобы отключить")
    parser.add_argument("--resign-playthrough",    type=float, default=0.10,
                        help="Доля игр без resign для калибровки (LC0-style). "
                             "0.10 = 10%% играем до конца. (default: 0.10)")
    parser.add_argument("--resign-wdl-threshold", type=float, default=0.85,
                        help="Сдача, если P(проигрыша) выше этого. Срабатывает "
                             "раньше порога по Q: при D≈0 значение 0.85 равно "
                             "Q < -0.70 (default: 0.85)")
    parser.add_argument("--lr-restarts", action="store_true",
                        help="Тёплые рестарты косинуса (раньше были всегда)")
    parser.add_argument("--resign-wdl-early", type=float, default=0.95,
                        help="То же на ранних итерациях (default: 0.95)")
    parser.add_argument("--resign-threshold-early", type=float, default=-0.99,
                        help="Порог сдачи на ранних итерациях (default: -0.99)")
    parser.add_argument("--resign-warmup-iters",  type=int,   default=30,
                        help="Итераций до перехода к финальному порогу (default: 30)")
    parser.add_argument("--resign-consec",        type=int,   default=3,
                        help="Ходов подряд для сдачи (default: 3)")
    parser.add_argument("--resign-min-move",      type=int,   default=20,
                        help="Минимальный ход для сдачи (default: 20)")
    parser.add_argument("--force-save",           action="store_true",
                        help="Сохранять чекпоинт даже если policy_loss < collapse_threshold")
    parser.add_argument("--contempt",             type=float, default=0.0,
                        help="Сдвиг Q в селекции PUCT на накопленный draw-prob. "
                             "0.0 = обычный режим. +N → избегать ничьих (полезно vs FSF), "
                             "-N → принимать ничьи. В чистом self-play оставлять 0.0 — "
                             "обе стороны применят его симметрично и исказят value-таргеты.")

    # FSF integration (optional)
    parser.add_argument("--fsf-path",             type=str, default=None,
                        help="Путь к Fairy-Stockfish бинарнику (включает FSF режим)")
    parser.add_argument("--fsf-nodes",            type=int, default=500,
                        help="Лимит nodes для FSF в обычном режиме (default: 500)")
    parser.add_argument("--fsf-mcts-sims",        type=int, default=100,
                        help="MCTS симуляций при игре против FSF (default: 100)")
    parser.add_argument("--fsf-value-alpha",      type=float, default=0.7,
                        help="Вес FSF eval в value target: alpha*eval + (1-alpha)*result (default: 0.7)")
    parser.add_argument("--fsf-skill", type=int, default=None,
                        help="Fairy-Stockfish Skill Level (-20..20) для обычных FSF-генераторов")
    parser.add_argument("--fsf-elo", type=int, default=None,
                        help="Включить UCI_LimitStrength и задать UCI_Elo для обычных FSF-генераторов")

    # Curriculum training
    parser.add_argument("--curriculum",           action="store_true",
                        help="Curriculum mode: FSF как адаптивный учитель (требует --fsf-path)")
    parser.add_argument("--fsf-skill-start", type=int, default=None,
                        help="Начальный Skill Level в curriculum; без флага — Random mover")
    parser.add_argument("--fsf-nodes-start",      type=int, default=0,
                        help=argparse.SUPPRESS)
    parser.add_argument("--fsf-nodes-max",        type=int, default=10000,
                        help=argparse.SUPPRESS)
    parser.add_argument("--curriculum-sp-ratio",  type=float, default=0.0,
                        help="Доля self-play в curriculum (0.0=только FSF, 0.2=20%% self-play)")
    parser.add_argument("--curriculum-promote",   type=float, default=0.55,
                        help="Winrate для повышения сложности FSF (default: 0.55)")
    parser.add_argument("--curriculum-demote",    type=float, default=0.35,
                        help="Winrate для снижения сложности FSF (default: 0.35)")
    parser.add_argument("--curriculum-window",    type=int,   default=3,
                        help="Итераций для усреднения winrate (default: 3)")

    # Lagged opponent: play against an old checkpoint
    parser.add_argument("--lag-interval",     type=int,   default=0,
                        help="Сохранять снимок весов каждые N итераций (0=отключено, рек. 5)")
    parser.add_argument("--lag-ratio",        type=float, default=0.0,
                        help="Доля self-play игр против lagged чекпоинта (0.0=отключено, рек. 0.3)")
    parser.add_argument("--lag-pool-size",    type=int,   default=5,
                        help="Максимальное число хранимых снимков (default: 5)")
    parser.add_argument("--lag-sims",         type=int,   default=50,
                        help="MCTS симуляций для lagged оппонента (default: 50)")

    # Softened FSF
    parser.add_argument("--fsf-random-prob",  type=float, default=0.0,
                        help="Вероятность случайного хода FSF (0=детерминированный, 0.4=40%% рандом)")

    # Buffer window size and game length
    parser.add_argument("--fpu", type=float, default=None,
                        help="Пессимизм поиска к непосещённым ходам (умолчание "
                             "движка 0.33). Выше — поиск сильнее доверяет политике")
    parser.add_argument("--value-err-weight-power", type=float, default=0.0,
                        help="Взвешивать backup по value_error: 1/(0.05+err)^power (0=выкл)")
    parser.add_argument("--q-fpu-weight", type=float, default=0.0,
                        help="Доля смешивания Q(s,a)-головы с FPU на непосещённых узлах [0,1] (0=выкл)")
    parser.add_argument("--policy-temp", type=float, default=1.0,
                        help="Температура приоритета в поиске: <1 заостряет, >1 размывает")
    parser.add_argument("--trt-inference", action="store_true",
                        help="инференс self-play через TensorRT FP16 + OnnxParserRefitter "
                             "(движок собирается один раз, веса обновляются за ~6 с)")
    parser.add_argument("--cuda-engine", action="store_true",
                        help="use native C++/CUDA FP16 engine with CUDA Graphs for self-play")
    parser.add_argument("--qat", action="store_true",
                        help="Включить INT8 QAT (fake-quant trunk) с экспортом в Q/DQ ONNX")
    parser.add_argument("--qat-calib-batches", type=int, default=16,
                        help="Число батчей калибровки QAT из буфера при старте (default: 16)")
    parser.add_argument("--buffer-max",       type=int,   default=1_000_000,
                        help="Максимальный размер replay буфера (default: 1000000, рек. 300000 при большом потоке данных)")
    parser.add_argument("--max-game-length",  type=int,   default=300,
                        help="Максимальная длина партии в полуходах (default: 300)")
    parser.add_argument("--opening-book", dest="book_path", type=str, default="",
                        help="JSON с линиями книги: доля партий пойдёт от плохих "
                             "для сети стартов против движка-учителя")
    parser.add_argument("--book-fraction", type=float, default=0.0,
                        help="Какая доля партий итерации идёт от книжных стартов")
    parser.add_argument("--book-min-eval", type=float, default=1.5,
                        help="Порог оценки движка, выше которого линия считается "
                             "плохой для чёрных")
    parser.add_argument("--book-fsf-nodes", type=int, default=20000,
                        help="Узлов движку-учителю в этих партиях")
    parser.add_argument("--book-fsf-path", type=str,
                        default="fairy-stockfish-largeboard_x86-64-bmi2",
                        help="Путь к движку для книжных партий (не включает курс)")
    parser.add_argument("--park-tail", action="store_true", default=False,
                        help="Отложить остаток пула на следующую итерацию, когда "
                             "новых партий нет, а живых слотов меньше половины")
    parser.add_argument("--park-after-plies", type=int, default=0,
                        help="Отложить партию, отыгравшую столько полуходов подряд, "
                             "и доиграть её позже в полной пачке (0 = выключено)")
    parser.add_argument("--timeout-as-draw",  action="store_true", default=False,
                        help="Таймаут = ничья (0.0) вместо оценки по материалу")

    args = parser.parse_args()

    # Reset buffer if requested — drop both legacy pickle and new npz form.
    if args.reset_buffer:
        for fname in ("buffer.npz", "buffer.pkl"):
            p = os.path.join(args.checkpoint_dir, fname)
            if os.path.exists(p):
                os.remove(p)
        # Otherwise the chunks silently come back on the next start.
        shutil.rmtree(buffer_io.chunk_dir(args.checkpoint_dir), ignore_errors=True)
        print("🗑️  Буфер сброшен\n")

    cfg = Config(
        num_channels=args.channels,
        num_res_blocks=args.res_blocks,
        num_transformer_blocks=args.transformer_blocks,
        transformer_heads=args.transformer_heads,
        enable_mlh=args.enable_mlh,
        simulations=args.simulations,
        fast_simulations=args.fast_simulations,
        fast_sim_fraction=args.fast_sim_fraction,
        playout_cap_train_only_full=args.playout_cap_train_only_full,
        c_puct=args.c_puct,
        games_per_iter=args.games,
        mcts_batch=args.mcts_batch,
        selfplay_groups=args.selfplay_groups,
        temperature=args.temperature,
        temperature_late=args.temperature_late,
        entropy_temp_ctrl=args.entropy_temp_ctrl,
        opponent_temperature=args.opponent_temperature,
        opening_plies=args.opening_plies,
        random_plies=args.random_plies,
        random_plies_fraction=args.random_plies_fraction,
        archive_restart_fraction=args.archive_restart_fraction,
        archive_restart_pool=args.archive_restart_pool,
        timeout_search_target=args.timeout_search_target,
        timeout_search_sims=args.timeout_search_sims,
        search_seed=(None if args.search_seed < 0 else args.search_seed),
        temperature_moves=args.temperature_moves,
        mcts_parallel_sims=args.mcts_parallel_sims,
        compile_inference=args.compile_inference,
        kld_threshold=args.kld_threshold,
        kld_check_every=args.kld_check_every,
        kld_min_sims_frac=args.kld_min_sims_frac,
        kld_enabled=args.kld_enabled,
        batch_size=args.batch_size,
        train_steps=args.train_steps,
        min_train_steps=args.min_train_steps,
        buffer_min_to_train=args.buffer_min_to_train,
        learning_rate=args.lr,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        save_every=args.save_every,
        latest_dir=args.latest_dir,
        log_every=args.log_every,
        max_iters=args.max_iters,
        seed=args.seed,
        value_loss_weight=args.value_loss_weight,
        value_q_weight=args.value_q_weight,
        value_balance=not args.no_value_balance,
        policy_target_mode=args.policy_target,
        gumbel_maxvisit_init=args.gumbel_maxvisit_init,
        gumbel_value_scale=args.gumbel_value_scale,
        policy_surprise_alpha=args.policy_surprise_alpha,
        forced_playouts_k=args.forced_playouts_k,
        rust_eval_cache=args.rust_eval_cache,
        kl_anchor=args.kl_anchor,
        kl_anchor_weight=args.kl_anchor_weight,
        kl_anchor_min_weight=args.kl_anchor_min_weight,
        kl_anchor_decay_iters=args.kl_anchor_decay_iters,
        legal_policy_mask=args.legal_policy_mask,
        adjudicate=args.adjudicate,
        adjudicate_q_gate=args.adjudicate_q_gate,
        rep_search_perslot=args.rep_search_perslot,
        dirichlet_eps=args.dirichlet_eps,
        mlh_loss_weight=args.mlh_loss_weight,
        future_loss_weight=args.future_loss_weight,
        enable_future=args.enable_future,
        qkv_bias=args.qkv_bias,
        use_rmsnorm=args.use_rmsnorm,
        piece_embed_dim=args.piece_embed_dim,
        qk_norm=args.qk_norm,
        gated_attention=args.gated_attention,
        swiglu=args.swiglu,
        attn_policy=args.attn_policy,
        smolgen_dim=args.smolgen,
        ffn_mult=args.ffn_mult,
        restricted_policy=args.restricted_policy,
        abs_pos_embed=args.abs_pos_embed,
        wide_value=args.wide_value,
        num_registers=args.registers,
        value_residual=args.value_residual,
        hyper_streams=args.hyper_streams,
        dca_k=args.dca_k,
        res_block_type=args.res_block_type,
        global_pool_interval=args.global_pool_interval,
        res_branch_zero_init=args.res_branch_zero_init,
        smolgen_mode=args.smolgen_mode,
        ray_scan=args.ray_scan,
        attn_value_head=args.attn_value_head,
        kv_heads=args.kv_heads,
        ffn_mult_schedule=args.ffn_mult_schedule,
        interleave_conv=args.interleave_conv,
        loop_blocks=args.loop_blocks,
        early_exit_layer=args.early_exit_layer,
        enable_attack_head=args.attack_head,
        enable_hl_gauss_value=args.hl_gauss_value,
        enable_q_head=args.q_head,
        canon_layers=args.canon_layers,
        enable_optimistic_policy=args.optimistic_policy,
        enable_value_error_head=args.value_error_head,
        enable_mtp=args.mtp_head,
        los_bias=args.los_bias,
        mtp_loss_weight=args.mtp_loss_weight,
        policy_optimism=args.policy_optimism,
        spectral_clip_every=args.spectral_clip_every,
        spectral_max_ratio=args.spectral_max_ratio,
        blunder_replay_alpha=args.blunder_replay_alpha,
        qat=args.qat,
        qat_calib_batches=args.qat_calib_batches,
        optimizer=args.optimizer,
        muon_lr=args.muon_lr,
        pretrain_epochs=args.pretrain_epochs,
        pretrain_only=args.pretrain_only,
        reset_scheduler=args.reset_scheduler,
        reset_optimizer=args.reset_optimizer,
        allow_arch_mismatch=args.allow_arch_mismatch,
        collapse_threshold=args.collapse_threshold,
        use_ema=args.use_ema,
        ema_decay=args.ema_decay,
        ema_window_iters=args.ema_window_iters,
        ema_start_iter=args.ema_start_iter,
        contempt=args.contempt,
        fsf_path=args.fsf_path,
        fsf_nodes=args.fsf_nodes,
        fsf_mcts_sims=args.fsf_mcts_sims,
        reset_ema=args.reset_ema,
        fsf_value_alpha=args.fsf_value_alpha,
        fsf_skill=args.fsf_skill,
        fsf_elo=args.fsf_elo,
        resign_threshold=args.resign_threshold,
        resign_threshold_early=args.resign_threshold_early,
        resign_wdl_threshold=args.resign_wdl_threshold,
        resign_wdl_early=args.resign_wdl_early,
        lr_restarts=args.lr_restarts,
        resign_warmup_iters=args.resign_warmup_iters,
        resign_consec=args.resign_consec,
        resign_min_move=args.resign_min_move,
        resign_playthrough=args.resign_playthrough,
        archive_dir=args.archive_dir,
        force_save=args.force_save,
        curriculum_mode=args.curriculum,
        curriculum_skill_current=args.fsf_skill_start,
        fsf_nodes_current=args.fsf_nodes_start,
        curriculum_nodes_min=0,
        curriculum_nodes_max=args.fsf_nodes_max,
        curriculum_self_play_ratio=args.curriculum_sp_ratio,
        curriculum_promote_threshold=args.curriculum_promote,
        curriculum_demote_threshold=args.curriculum_demote,
        curriculum_window=args.curriculum_window,
        lag_opponent_interval=args.lag_interval,
        lag_opponent_ratio=args.lag_ratio,
        lag_opponent_pool_size=args.lag_pool_size,
        lag_opponent_sims=args.lag_sims,
        fsf_noise_prob=args.fsf_random_prob,
        buffer_max=args.buffer_max,
        trt_inference=args.trt_inference,
        cuda_engine=args.cuda_engine,
        fpu=args.fpu,
        value_err_weight_power=args.value_err_weight_power,
        q_fpu_weight=args.q_fpu_weight,
        policy_temp=args.policy_temp,
        max_game_length=args.max_game_length,
        park_after_plies=args.park_after_plies,
        book_path=args.book_path,
        book_fraction=args.book_fraction,
        book_min_eval=args.book_min_eval,
        book_fsf_nodes=args.book_fsf_nodes,
        book_fsf_path=args.book_fsf_path,
        park_tail=args.park_tail,
        timeout_as_draw=args.timeout_as_draw,
    )
    train(cfg)
