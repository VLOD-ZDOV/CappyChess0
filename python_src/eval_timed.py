#!/usr/bin/env python3
"""Wall-clock timed tournament between two CapablancaNet checkpoints.

Each model plays sequential 1-game-at-a-time matches under identical base+inc
time control (no GPU contention), using UltraFastMCTS with hard per-move
wall-clock deadlines.
"""
import argparse
import math
import os
import sys
import time
from typing import List, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from compile_cache import configure_compile_cache

configure_compile_cache()

import torch

from capablanca_engine import CapablancaEngine
from eval import _wilson_ci, load_model, load_openings, move_to_uci
from mcts import UltraFastMCTS


def parse_tc(tc_str: str) -> Tuple[float, float]:
    """Parse time control '<base>+<inc>' or '<base>' in seconds."""
    text = tc_str.strip()
    if "+" in text:
        parts = text.split("+")
        if len(parts) != 2:
            raise ValueError(f"Invalid time control '{tc_str}': expected '<base>+<inc>'")
        base, inc = float(parts[0]), float(parts[1])
    else:
        base, inc = float(text), 0.0
    if base <= 0.0 or inc < 0.0:
        raise ValueError(f"Invalid time control '{tc_str}': base must be > 0 and inc >= 0")
    return base, inc


def budget_seconds(remaining: float, inc: float, moves_made: int) -> float:
    """Allocate wall-clock budget for the current move in seconds."""
    share = 30.0 if moves_made > 12 else 40.0
    t = remaining / share + inc * 0.8
    return max(0.05, min(t, remaining * 0.4))


def wilson_ci(wins: int, draws: int, losses: int) -> Tuple[float, float]:
    """95% Wilson score interval around expected match score."""
    total = wins + draws + losses
    if total <= 0:
        return 0.0, 1.0
    return _wilson_ci(wins + 0.5 * draws, total)


def elo_diff(score: float) -> float:
    """Convert expected score in [0, 1] to Elo difference."""
    p = max(1e-4, min(1.0 - 1e-4, score))
    return -400.0 * math.log10(1.0 / p - 1.0)


def _apply_opening(eng: CapablancaEngine, opening: List[str]) -> None:
    for uci in opening:
        legal_map = {move_to_uci(m): m for m in eng.get_legal_moves_int()}
        mv = legal_map.get(uci)
        if mv is None or not eng.make_move_int(mv):
            raise ValueError(f"Invalid opening move '{uci}'")


def _warmup_mcts(mcts_inst: UltraFastMCTS) -> None:
    for _ in range(4):
        eng = CapablancaEngine()
        mcts_inst.search_games([eng], 64)
    mcts_inst.nn_cache.clear()


def _play_one_game(
    mcts_sides: Tuple[UltraFastMCTS, UltraFastMCTS],
    base: float,
    inc: float,
    sim_cap: int,
    max_moves: int,
    timeout_as_draw: bool,
    opening: Optional[List[str]],
    rates: List[float],
) -> Tuple[float, dict]:
    """Play one timed game. Returns (white_result in {1.0, 0.5, 0.0}, per_side_stats)."""
    eng = CapablancaEngine()
    if opening:
        _apply_opening(eng, opening)

    clock = [base, base]
    stats = {
        0: {"moves": 0, "time": 0.0, "sims": 0, "flag": 0},
        1: {"moves": 0, "time": 0.0, "sims": 0, "flag": 0},
    }
    moves_made = 0
    winner_white: Optional[float] = None

    while not eng.is_game_over() and moves_made < max_moves:
        side = eng.side_to_move()
        mcts_cur = mcts_sides[side]
        budget = budget_seconds(clock[side], inc, moves_made)
        sims_target = max(mcts_cur._parallel_sims, min(sim_cap, max(64, int(rates[side] * budget))))

        t0 = time.perf_counter()
        pol = mcts_cur.search_games([eng], sims_target, deadline=t0 + budget)[0]
        legal = eng.get_legal_moves_int()
        idx = [eng.move_int_to_policy_idx(m) for m in legal]
        scores = [float(pol[i]) if i is not None else -1.0 for i in idx]
        best_i = max(range(len(legal)), key=scores.__getitem__)
        mv = int(legal[best_i])
        spent = time.perf_counter() - t0

        done = max(1, int(getattr(mcts_cur, "last_sims_done", sims_target)))
        rates[side] = 0.7 * rates[side] + 0.3 * (done / max(spent, 1e-3))

        stats[side]["moves"] += 1
        stats[side]["time"] += spent
        stats[side]["sims"] += done

        clock[side] -= spent
        if clock[side] <= 0.0:
            stats[side]["flag"] = 1
            winner_white = 0.0 if side == 0 else 1.0
            break
        clock[side] += inc

        eng.make_move_int(mv)
        moves_made += 1

    if winner_white is None:
        if eng.is_game_over():
            res = eng.game_result()
        elif timeout_as_draw:
            res = 0
        else:
            res = eng.material_result()
        winner_white = 1.0 if res > 0 else (0.0 if res < 0 else 0.5)

    return winner_white, stats


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Timed NN vs NN tournament (equal wall-clock per game)")
    ap.add_argument("model_a", help="Candidate checkpoint (.pth[:ema|:model])")
    ap.add_argument("model_b", help="Baseline checkpoint (.pth[:ema|:model])")
    ap.add_argument("--tc", default="10+0.15", help="Time control <base>+<inc> seconds (default: 10+0.15)")
    ap.add_argument("--games", type=int, default=100, help="Total games (paired alternating colors)")
    ap.add_argument("--openings", default=None, help="Path to UCI opening book")
    ap.add_argument("--compile-inference", choices=["none", "default", "reduce-overhead"], default="default")
    ap.add_argument("--parallel-sims", type=int, default=8)
    ap.add_argument("--sim-cap", type=int, default=100000)
    ap.add_argument("--max-moves", type=int, default=150)
    ap.add_argument("--timeout-as-draw", action="store_true", default=False)
    ap.add_argument("--fpu", type=float, default=None)
    ap.add_argument("--c-puct", type=float, default=1.0)
    ap.add_argument("--c-puct-b", type=float, default=None)
    ap.add_argument("--policy-temp", type=float, default=1.3)
    ap.add_argument("--policy-temp-b", type=float, default=None)
    ap.add_argument("--eval-cache", type=int, default=65536)
    ap.add_argument("--value-err-power", type=float, default=0.0,
                    help="Weight backup by value_error uncertainty: 1/(0.05+err)^power for model A")
    ap.add_argument("--value-err-power-b", type=float, default=0.0,
                    help="Same for model B")
    ap.add_argument("--q-fpu-weight", type=float, default=0.0,
                    help="Blend weight [0,1] for per-move Q(s,a) prior into FPU for model A")
    ap.add_argument("--q-fpu-weight-b", type=float, default=0.0,
                    help="Same for model B")
    return ap


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    base, inc = parse_tc(args.tc)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compile_mode = None if args.compile_inference == "none" else args.compile_inference

    net_a, name_a, tag_a, desc_a = load_model(args.model_a, device)
    net_b, name_b, tag_b, desc_b = load_model(args.model_b, device)
    print(f"Устройство: {device}")
    print(f"  A: {name_a} ({desc_a}{tag_a})")
    print(f"  B: {name_b} ({desc_b}{tag_b})")

    openings = load_openings(args.openings) if args.openings else None
    if openings:
        print(f"Дебютная книга: {len(openings)} позиций ({args.openings})")

    c_puct_b = args.c_puct if args.c_puct_b is None else args.c_puct_b
    ptemp_b = args.policy_temp if args.policy_temp_b is None else args.policy_temp_b

    base_kwargs = dict(
        batch_size=1,
        parallel_sims=args.parallel_sims,
        add_dirichlet=False,
        compile_mode=compile_mode,
        nn_cache=True,
        kld_threshold=0.0,
        disable_early_stop=True,
        rust_fpu=args.fpu,
        rust_eval_cache_size=args.eval_cache,
    )
    mcts_a = UltraFastMCTS(
        net_a, device,
        c_puct=args.c_puct, rust_c_puct=args.c_puct,
        policy_temp=args.policy_temp,
        value_err_weight_power=args.value_err_power,
        q_fpu_weight=args.q_fpu_weight,
        **base_kwargs,
    )
    mcts_b = UltraFastMCTS(
        net_b, device,
        c_puct=c_puct_b, rust_c_puct=c_puct_b,
        policy_temp=ptemp_b,
        value_err_weight_power=args.value_err_power_b,
        q_fpu_weight=args.q_fpu_weight_b,
        **base_kwargs,
    )

    print("Прогрев моделей перед матчем...")
    _warmup_mcts(mcts_a)
    _warmup_mcts(mcts_b)

    print(f"\nМатч на время: {name_a} vs {name_b} | контроль {base:g}+{inc:g}s | {args.games} партий")

    wins_a = draws = wins_b = 0
    agg = {
        "a": {"moves": 0, "time": 0.0, "sims": 0, "flags": 0},
        "b": {"moves": 0, "time": 0.0, "sims": 0, "flags": 0},
    }
    rates_ab = [500.0, 500.0]
    t_match = time.time()

    for g in range(args.games):
        pair_idx = g // 2
        opening = openings[pair_idx % len(openings)] if openings else None
        a_is_white = (g % 2 == 0)
        mcts_sides = (mcts_a, mcts_b) if a_is_white else (mcts_b, mcts_a)
        side_rates = [rates_ab[0], rates_ab[1]] if a_is_white else [rates_ab[1], rates_ab[0]]

        res_w, g_stats = _play_one_game(
            mcts_sides, base, inc, args.sim_cap, args.max_moves,
            args.timeout_as_draw, opening, side_rates,
        )
        if a_is_white:
            rates_ab = [side_rates[0], side_rates[1]]
            res_a = res_w
            map_ab = {0: "a", 1: "b"}
        else:
            rates_ab = [side_rates[1], side_rates[0]]
            res_a = 1.0 - res_w
            map_ab = {0: "b", 1: "a"}

        if res_a > 0.75:
            wins_a += 1
        elif res_a < 0.25:
            wins_b += 1
        else:
            draws += 1

        for s_idx, key in map_ab.items():
            agg[key]["moves"] += g_stats[s_idx]["moves"]
            agg[key]["time"] += g_stats[s_idx]["time"]
            agg[key]["sims"] += g_stats[s_idx]["sims"]
            agg[key]["flags"] += g_stats[s_idx]["flag"]

        done_g = g + 1
        if done_g % 10 == 0 or done_g == args.games:
            wr = (wins_a + 0.5 * draws) / done_g
            print(
                f"  [{done_g:>3}/{args.games}] {name_a}: +{wins_a}/={draws}/-{wins_b} "
                f"({wr:.1%}) | {time.time() - t_match:.0f}s",
                flush=True,
            )

    total = wins_a + draws + wins_b
    score = (wins_a + 0.5 * draws) / total if total else 0.0
    ci_lo, ci_hi = wilson_ci(wins_a, draws, wins_b)
    d_elo = elo_diff(score)

    print("\n" + "=" * 70)
    print(f"Итог ({args.tc}, {total} партий, {(time.time() - t_match)/60:.1f} мин):")
    print(f"  {name_a} vs {name_b}: {wins_a}W / {draws}D / {wins_b}L | "
          f"{score:.1%}  CI [{ci_lo:.1%}, {ci_hi:.1%}]  ({d_elo:+.0f} Elo)")
    for label, key in ((name_a, "a"), (name_b, "b")):
        st = agg[key]
        mv = max(1, st["moves"])
        tm = max(1e-6, st["time"])
        print(
            f"  {label:<18} | ходов={st['moves']:5d} | ср. сим/ход={st['sims']/mv:6.1f} | "
            f"сим/с={st['sims']/tm:6.1f} | флагов={st['flags']}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
