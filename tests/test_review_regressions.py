import io
import json
import os
import random
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "python_src"))
sys.path.insert(0, SRC)

import mcts
import train
from model import (
    CapablancaNet,
    RestrictedPolicyHead,
    architecture_dict,
    architecture_hash,
    architecture_mismatch,
    build_net_from_state_dict,
)


def tiny_net(**kwargs):
    options = dict(
        num_channels=8,
        num_res_blocks=0,
        num_transformer_blocks=1,
        transformer_heads=2,
        attn_policy=True,
        enable_mlh=False,
        enable_future=False,
    )
    options.update(kwargs)
    return CapablancaNet(**options)


class ModelRegressions(unittest.TestCase):
    def test_smolgen_stays_zero_initialized(self):
        net = tiny_net(smolgen_dim=8)
        self.assertTrue(torch.all(net.smolgen_shared.weight == 0))

    def test_relative_indices_are_not_saved(self):
        net = tiny_net()
        self.assertNotIn(
            "transformer_blocks.0.attn.rpb.relative_indices", net.state_dict())

    def test_future_head_is_training_only(self):
        net = tiny_net(enable_future=True)
        self.assertIsNotNone(net(torch.zeros(1, 139, 8, 10))[3])
        net.eval()
        with torch.no_grad():
            self.assertIsNone(net(torch.zeros(1, 139, 8, 10))[3])

    def test_restricted_policy_also_restricts_future_head(self):
        net = CapablancaNet(
            num_channels=1, num_res_blocks=0, num_transformer_blocks=0,
            enable_mlh=False, enable_future=True, restricted_policy=True)
        self.assertIsInstance(net.policy_head, RestrictedPolicyHead)
        self.assertIsInstance(net.future_head, RestrictedPolicyHead)
        self.assertEqual(net.policy_head.n_out, net.future_head.n_out)

    def test_plain_ffn_multiplier_is_reconstructed(self):
        net = tiny_net(ffn_mult=4)
        rebuilt, sd = build_net_from_state_dict(net.state_dict())
        self.assertEqual(rebuilt.ffn_mult, 4)
        self.assertTrue(set(sd).issubset(rebuilt.state_dict()))

    def test_policy_head_flags_are_validated(self):
        with self.assertRaises(ValueError):
            tiny_net(restricted_policy=True)

    def test_gated_attention_starts_near_identity_and_round_trips(self):
        net = tiny_net(gated_attention=True)
        gate = net.transformer_blocks[0].attn.attn_output_gate
        self.assertTrue(torch.all(gate.weight == 0))
        self.assertTrue(torch.all(gate.bias == 4.0))
        net.eval()
        with torch.no_grad():
            policy, value, _, _ = net(torch.zeros(1, 139, 8, 10))
        self.assertTrue(torch.isfinite(policy).all())
        self.assertTrue(torch.isfinite(value).all())

        rebuilt, sd = build_net_from_state_dict(net.state_dict())
        self.assertTrue(rebuilt.gated_attention)
        self.assertIn("transformer_blocks.0.attn.attn_output_gate.weight", sd)

    def test_dca_starts_as_plain_residual_and_round_trips(self):
        base = tiny_net(num_transformer_blocks=3).eval()
        dca = tiny_net(num_transformer_blocks=3, dca_k=2).eval()
        self.assertTrue(torch.any(dca.dca_final_grn.proj.weight != 0))
        dca.load_state_dict(base.state_dict(), strict=False)
        with torch.no_grad():
            for block in dca.transformer_blocks:
                block.dca_grn.proj.weight.zero_()
            dca.dca_final_grn.proj.weight.zero_()
        board = torch.randn(2, 139, 8, 10)
        with torch.no_grad():
            expected = base(board)
            actual = dca(board)
        for exp, act in zip(expected[:3], actual[:3]):
            if exp is not None:
                self.assertLess(float((exp - act).abs().max()), 1e-5)
        rebuilt, sd = build_net_from_state_dict(dca.state_dict())
        self.assertEqual(rebuilt.dca_k, 2)
        self.assertIn("dca_final_grn.bias", sd)

    def test_dca_dynamic_gate_receives_gradient(self):
        net = tiny_net(num_transformer_blocks=3, dca_k=2).train()
        policy, value, _, _ = net(torch.randn(2, 139, 8, 10))
        (policy.square().mean() + value.square().mean()).backward()
        grads = [block.dca_grn.proj.weight.grad for block in net.transformer_blocks]
        grads.append(net.dca_final_grn.proj.weight.grad)
        self.assertTrue(any(g is not None and torch.isfinite(g).all() and g.abs().max() > 0
                            for g in grads))


    def test_architecture_metadata_round_trips_new_resnet_variants(self):
        net = tiny_net(num_res_blocks=4, res_block_type="bottleneck",
                       global_pool_interval=2, res_branch_zero_init=True)
        rebuilt, sd = build_net_from_state_dict(net.state_dict())
        self.assertEqual(rebuilt.res_block_type, "bottleneck")
        self.assertEqual(rebuilt.global_pool_interval, 2)
        self.assertEqual(architecture_dict(rebuilt), architecture_dict(net))
        self.assertEqual(architecture_hash(architecture_dict(rebuilt)),
                         architecture_hash(architecture_dict(net)))
        self.assertTrue(set(sd).issubset(rebuilt.state_dict()))

    def test_residual_branch_zero_init_and_global_mix_start_at_zero(self):
        for kind in ("default", "bottleneck"):
            net = tiny_net(num_res_blocks=2, res_block_type=kind,
                           global_pool_interval=1, res_branch_zero_init=True)
            for block in net.res_blocks:
                norm = block.bn_expand if kind == "bottleneck" else block.bn2
                self.assertTrue(torch.all(norm.weight == 0))
                self.assertTrue(torch.all(block.global_mix.expand.weight == 0))

    def test_architecture_hash_detects_mismatch(self):
        arch = architecture_dict(tiny_net())
        changed = dict(arch, num_registers=4)
        self.assertIn("num_registers", architecture_mismatch(arch, changed))
        self.assertEqual(architecture_hash(arch), architecture_hash(dict(arch)))
        with self.assertRaises(RuntimeError):
            train._check_arch_compatibility(arch, changed, allow_mismatch=False)
        self.assertTrue(train._check_arch_compatibility(
            arch, changed, allow_mismatch=True))


class TrainingRegressions(unittest.TestCase):
    @staticmethod
    def make_samples():
        samples = []
        for value in (1.0, 0.0, -1.0):
            for _ in range(50):
                samples.append((
                    np.zeros(11120, dtype=np.float16),
                    (np.array([0], dtype=np.int16), np.array([1], dtype=np.float16)),
                    value, 0.0, -1, -1.0,
                ))
        return samples

    def test_legal_policy_mask_round_trip_and_legacy_fallback(self):
        sample = train.pack_sample_sparse(
            np.zeros(11120, dtype=np.float16),
            (np.array([1, 2], dtype=np.int16),
             np.array([0.4, 0.6], dtype=np.float16)),
            1.0, 0.2, -1, -1.0,
            np.array([1, 2, 3], dtype=np.int16))
        legacy = sample[:6]
        buf = train.ReplayBuffer(4)
        buf.push([sample, legacy])
        boards, policies, values, mlh, future, masks = buf.collate_indices(
            [0, 1], torch.device("cpu"))
        self.assertEqual(int(masks[0].sum()), 3)
        self.assertTrue(torch.equal(masks[0, 1:4], torch.ones(3, dtype=torch.bool)))
        self.assertEqual(int(masks[1].sum()), 7000)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "buffer.npz")
            buf.save_npz(path)
            loaded = train.ReplayBuffer(4)
            loaded.load_npz(path)
            np.testing.assert_array_equal(loaded.row(0)[6], np.array([1, 2, 3]))
            self.assertEqual(len(loaded.row(1)[6]), 0)

    def test_balanced_sampling_updates_draw_statistics(self):
        buf = train.ReplayBuffer(200)
        buf.push(self.make_samples())
        indices = buf.sample_balanced_indices(300)
        expected = np.bincount(indices, minlength=200)
        np.testing.assert_array_equal(buf._draws, expected)
        self.assertEqual(int(buf._draws.sum()), 300)

    def test_config_is_single_source_for_model_architecture(self):
        cfg = train.Config(num_channels=32, num_res_blocks=2,
                           num_transformer_blocks=1, transformer_heads=4,
                           res_block_type="bottleneck", global_pool_interval=1,
                           res_branch_zero_init=True)
        net = CapablancaNet(**cfg.model_kwargs())
        self.assertEqual(net.res_block_type, "bottleneck")
        self.assertEqual(net.global_pool_interval, 1)
        self.assertTrue(net.res_branch_zero_init)
        direct = CapablancaNet()
        from_config = CapablancaNet(**train.Config().model_kwargs())
        self.assertEqual(architecture_dict(direct), architecture_dict(from_config))

    def test_consistent_search_defaults_and_validation(self):
        cfg = train.Config()
        self.assertEqual(cfg.c_puct, 1.745)
        self.assertEqual(cfg.mcts_parallel_sims, 8)
        with self.assertRaises(ValueError):
            train.Config(save_every=0)
        with self.assertRaises(ValueError):
            train.Config(opening_plies=4)
        with self.assertRaises(ValueError):
            train.Config(dca_k=1, num_transformer_blocks=0)
        with self.assertRaises(ValueError):
            train.Config(dca_k=1, hyper_streams=2)

    def test_every_generator_receives_search_config(self):
        cfg = train.Config(
            c_puct=1.4, rep_search_perslot=True, compile_inference="default",
            trt_inference=False, fpu=0.7, policy_temp=0.9, dirichlet_eps=0.2)
        with patch.object(train, "UltraFastMCTS", return_value="tree") as factory:
            result = train._make_mcts(
                object(), cfg, torch.device("cpu"), 32, add_dirichlet=False)
        self.assertEqual(result, "tree")
        kwargs = factory.call_args.kwargs
        self.assertEqual(kwargs["c_puct"], 1.4)
        self.assertEqual(kwargs["rust_c_puct"], 1.4)
        self.assertTrue(kwargs["rep_search_perslot"])
        self.assertEqual(kwargs["compile_mode"], "default")
        self.assertEqual(kwargs["rust_fpu"], 0.7)
        self.assertEqual(kwargs["policy_temp"], 0.9)
        self.assertEqual(kwargs["dirichlet_eps"], 0.2)
        self.assertEqual(kwargs["kld_threshold"], cfg.kld_threshold)

    def test_new_tree_applies_rust_settings(self):
        search = mcts.UltraFastMCTS.__new__(mcts.UltraFastMCTS)
        search._parallel_sims = 8
        search.contempt = 0.0
        search.add_dirichlet = True
        search._rep_search_perslot = True
        search._rust_c_puct = 1.4
        search._rust_fpu = None
        search._dirichlet_eps = 0.2

        class FakeRust:
            def __init__(self, engines, parallel, seed):
                self.calls = []

            def __getattr__(self, name):
                def setter(*args):
                    self.calls.append((name, args))
                return setter

        with patch.object(mcts, "_RustMCTS", FakeRust):
            tree = search.new_tree([object()])
        calls = dict(tree.calls)
        self.assertEqual(calls["set_c_puct"], (1.4,))
        self.assertEqual(calls["set_rep_search_perslot"], (True,))
        self.assertEqual(calls["set_dirichlet_eps"], (0.2,))

    def test_muon_only_gets_linear_weights(self):
        net = tiny_net(hyper_streams=2)
        cfg = train.Config(optimizer="muon")
        optimizer = train.build_optimizer(net, cfg, torch.device("cpu"))
        muon_ids = {id(p) for p in optimizer.opts[1].param_groups[0]["params"]}
        self.assertTrue(muon_ids)
        for name, param in net.named_parameters():
            if "bias_table" in name or "res_logits" in name:
                self.assertNotIn(id(param), muon_ids, name)

    def test_curriculum_changes_skill_not_node_count(self):
        cfg = train.Config(curriculum_skill_current=None)
        train._advance_curriculum_skill(cfg, promote=True)
        self.assertEqual(cfg.curriculum_skill_current, -20)
        train._advance_curriculum_skill(cfg, promote=True)
        self.assertEqual(cfg.curriculum_skill_current, -18)
        train._advance_curriculum_skill(cfg, promote=False)
        self.assertEqual(cfg.curriculum_skill_current, -20)
        train._advance_curriculum_skill(cfg, promote=False)
        self.assertIsNone(cfg.curriculum_skill_current)
        self.assertEqual(cfg.fsf_nodes, 500)

    def test_fsf_schedule_scales_with_game_budget(self):
        self.assertEqual(train.get_fsf_schedule(0, 128), (1152, 269, 3))
        self.assertEqual(train.get_fsf_schedule(30, 128), (2304, 288, 5))
        self.assertEqual(train.get_fsf_schedule(0, 64), (576, 134, 3))
        self.assertEqual(train.get_fsf_schedule(50, 64), (64, 0, 0))

    def test_book_sampling_honours_python_seed(self):
        lines = {"lines": [
            {"moves": ["a2a4"], "eval": 2.0},
            {"moves": ["b2b4"], "eval": 2.0},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "book.json")
            with open(path, "w") as handle:
                json.dump(lines, handle)
            cfg = train.Config(book_path=path, book_min_eval=1.0)
            random.seed(123)
            first = train._load_book_openings(cfg, 10)
            random.seed(123)
            second = train._load_book_openings(cfg, 10)
        self.assertEqual(first, second)

    def test_fsf_best_move_stops_on_eof(self):
        wrapper = train.FairyStockfishWrapper.__new__(train.FairyStockfishWrapper)
        wrapper.proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO())
        with self.assertRaisesRegex(RuntimeError, "closed unexpectedly"):
            wrapper.best_move([], nodes=1)

    def test_gumbel_config_exposes_sigma_parameters_and_disables_early_stop(self):
        cfg_gumbel = train.Config(
            num_channels=32, num_res_blocks=1, num_transformer_blocks=1,
            transformer_heads=4, policy_target_mode="gumbel",
            gumbel_maxvisit_init=20.0, gumbel_value_scale=0.05,
        )
        net = train.CapablancaNet(**cfg_gumbel.model_kwargs())
        mcts_g = train._make_mcts(net, cfg_gumbel, torch.device("cpu"), batch_size=4, add_dirichlet=True)
        self.assertTrue(mcts_g.disable_early_stop)
        self.assertEqual(cfg_gumbel.gumbel_maxvisit_init, 20.0)
        self.assertEqual(cfg_gumbel.gumbel_value_scale, 0.05)

        cfg_visits = train.Config(
            num_channels=32, num_res_blocks=1, num_transformer_blocks=1,
            transformer_heads=4, policy_target_mode="visits",
        )
        mcts_v = train._make_mcts(net, cfg_visits, torch.device("cpu"), batch_size=4, add_dirichlet=True)
        self.assertFalse(mcts_v.disable_early_stop)

    def test_policy_surprise_weights_emphasize_high_kl_and_keep_unit_mean(self):
        policies = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        logits = torch.tensor([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
        log_probs = torch.log_softmax(logits, dim=1)

        w_off = train.compute_policy_surprise_weights(policies, log_probs, alpha=0.0)
        self.assertTrue(torch.allclose(w_off, torch.ones(2)))

        w_on = train.compute_policy_surprise_weights(policies, log_probs, alpha=0.5)
        self.assertAlmostEqual(float(w_on.mean()), 1.0, places=5)
        self.assertGreater(float(w_on[1]), float(w_on[0]))

    def test_balanced_eval_book_loads_cleanly(self):
        import eval as eval_mod
        book_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "python_src", "books", "balanced_8ply.txt",
        )
        openings = eval_mod.load_openings(book_path)
        self.assertGreaterEqual(len(openings), 100)
        self.assertTrue(all(len(line) == 8 for line in openings))

    def test_effective_kl_anchor_weight_decay(self):
        cfg = train.Config(
            kl_anchor="dummy.pth",
            kl_anchor_weight=0.20,
            kl_anchor_min_weight=0.02,
            kl_anchor_decay_iters=10,
        )
        self.assertAlmostEqual(train.effective_kl_anchor_weight(cfg, 1), 0.20, places=6)
        self.assertAlmostEqual(train.effective_kl_anchor_weight(cfg, 6), 0.11, places=6)
        self.assertAlmostEqual(train.effective_kl_anchor_weight(cfg, 11), 0.02, places=6)
        self.assertAlmostEqual(train.effective_kl_anchor_weight(cfg, 20), 0.02, places=6)

    def test_configure_compile_cache_sets_persistent_env_and_respects_override(self):
        import compile_cache

        keys = ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_FX_GRAPH_CACHE")
        saved = {k: os.environ.get(k) for k in keys}
        try:
            for k in keys:
                os.environ.pop(k, None)
            with tempfile.TemporaryDirectory() as tmp:
                inductor_dir = compile_cache.configure_compile_cache(cache_root=tmp)
                expected_inductor = os.path.join(tmp, "inductor")
                expected_triton = os.path.join(tmp, "triton")
                self.assertEqual(inductor_dir, expected_inductor)
                self.assertEqual(os.environ.get("TORCHINDUCTOR_CACHE_DIR"), expected_inductor)
                self.assertEqual(os.environ.get("TRITON_CACHE_DIR"), expected_triton)
                self.assertEqual(os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE"), "1")
                self.assertTrue(os.path.isdir(expected_inductor))
                self.assertTrue(os.path.isdir(expected_triton))

                # Explicit caller override must be preserved via setdefault.
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = expected_inductor + "_custom"
                compile_cache.configure_compile_cache(cache_root=tmp)
                self.assertEqual(
                    os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
                    expected_inductor + "_custom",
                )
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_mcts_sync_weights_updates_copy_and_clears_state(self):
        import copy

        src = CapablancaNet(
            num_channels=16,
            num_res_blocks=1,
            num_transformer_blocks=0,
            enable_mlh=False,
            enable_future=False,
        )
        mcts_inst = mcts.UltraFastMCTS(
            src, torch.device("cpu"), batch_size=4, nn_cache=True,
        )
        if mcts_inst.net is src:
            mcts_inst.net = copy.deepcopy(src)

        mcts_inst.nn_cache[b"k"] = ("cached",)
        mcts_inst._kld_early_exits = 3
        mcts_inst._kld_total_calls = 10
        mcts_inst._kld_sims_saved = 40
        mcts_inst._kld_sims_requested = 100

        with torch.no_grad():
            for p in src.parameters():
                p.add_(0.25)

        self.assertTrue(mcts_inst.sync_weights(src))
        dst = mcts_inst.net._orig_mod if hasattr(mcts_inst.net, "_orig_mod") else mcts_inst.net
        for s_p, d_p in zip(src.parameters(), dst.parameters()):
            self.assertTrue(torch.allclose(d_p.float(), s_p.float(), atol=2e-2))
        self.assertEqual(len(mcts_inst.nn_cache), 0)
        self.assertEqual(mcts_inst._kld_early_exits, 0)
        self.assertEqual(mcts_inst._kld_total_calls, 0)
        self.assertEqual(mcts_inst._kld_sims_saved, 0)
        self.assertEqual(mcts_inst._kld_sims_requested, 0)

    def test_entropy_temp_ctrl_default_and_override(self):
        self.assertTrue(train.Config().entropy_temp_ctrl)
        self.assertFalse(train.Config(entropy_temp_ctrl=False).entropy_temp_ctrl)

    def test_export_onnx_static_batch_arg_parser(self):
        import export_onnx

        parser = export_onnx.build_arg_parser()
        args = parser.parse_args(["ckpt.pth:ema", "out.onnx", "--static-batch", "16"])
        self.assertEqual(args.checkpoint, "ckpt.pth:ema")
        self.assertEqual(args.output, "out.onnx")
        self.assertEqual(args.static_batch, 16)

        defaults = parser.parse_args(["ckpt.pth"])
        self.assertEqual(defaults.output, "capablanca.onnx")
        self.assertEqual(defaults.static_batch, 0)

    def test_buffer_io_compress_chunks_env_roundtrip(self):
        import buffer_io

        samples = [
            (
                np.zeros((139, 8, 10), dtype=np.float16),
                (np.array([1, 5], dtype=np.int16), np.array([0.75, 0.25], dtype=np.float16)),
                1.0,
                0.25,
                42,
                0.125,
                np.array([1, 5, 9], dtype=np.int16),
            )
            for _ in range(16)
        ]
        prev = os.environ.get("CAPABLANCA_COMPRESS_CHUNKS")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                plain_dir = os.path.join(tmp, "plain")
                comp_dir = os.path.join(tmp, "comp")
                os.environ.pop("CAPABLANCA_COMPRESS_CHUNKS", None)
                self.assertTrue(buffer_io.write_chunk(plain_dir, 1, samples))
                os.environ["CAPABLANCA_COMPRESS_CHUNKS"] = "1"
                self.assertTrue(buffer_io.write_chunk(comp_dir, 1, samples))

                plain_path = os.path.join(plain_dir, "iter_000001.npz")
                comp_path = os.path.join(comp_dir, "iter_000001.npz")
                self.assertLess(os.path.getsize(comp_path), os.path.getsize(plain_path))

                loaded = buffer_io.read_archive(comp_path)
                roundtripped = buffer_io.arrays_to_samples(loaded)
                self.assertEqual(len(roundtripped), len(samples))
                self.assertTrue(np.array_equal(roundtripped[0][0], samples[0][0]))
                self.assertTrue(np.array_equal(roundtripped[0][1][0], samples[0][1][0]))
                self.assertAlmostEqual(roundtripped[0][2], 1.0)
                self.assertEqual(roundtripped[0][4], 42)
                self.assertTrue(np.array_equal(roundtripped[0][6], samples[0][6]))
        finally:
            if prev is None:
                os.environ.pop("CAPABLANCA_COMPRESS_CHUNKS", None)
            else:
                os.environ["CAPABLANCA_COMPRESS_CHUNKS"] = prev

    def test_distill_load_teacher_honors_ema_and_live(self):
        import distill

        net = tiny_net(smolgen_dim=8)
        live_sd = {k: v.clone() for k, v in net.state_dict().items()}
        ema_sd = {k: (v + 1.0 if v.is_floating_point() else v.clone()) for k, v in live_sd.items()}
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = os.path.join(tmp, "teacher.pth")
            torch.save({"model": live_sd, "ema": ema_sd}, ckpt_path)

            t_live, _ = distill.load_teacher(ckpt_path + ":model", torch.device("cpu"))
            t_ema, _ = distill.load_teacher(ckpt_path + ":ema", torch.device("cpu"))

            p_live = next(t_live.parameters()).detach()
            p_ema = next(t_ema.parameters()).detach()
            self.assertFalse(torch.allclose(p_live, p_ema))
            self.assertTrue(torch.allclose(p_ema, p_live + 1.0, atol=1e-5))

    def test_eval_timed_parse_tc_and_budget_bounds(self):
        import eval_timed

        self.assertEqual(eval_timed.parse_tc("10+0.15"), (10.0, 0.15))
        self.assertEqual(eval_timed.parse_tc("30"), (30.0, 0.0))
        with self.assertRaises(ValueError):
            eval_timed.parse_tc("0+1")

        b_open = eval_timed.budget_seconds(10.0, 0.15, 2)
        b_mid = eval_timed.budget_seconds(10.0, 0.15, 20)
        self.assertGreater(b_mid, b_open)
        self.assertGreaterEqual(b_open, 0.05)
        self.assertLessEqual(b_mid, 10.0 * 0.4)

        ap = eval_timed.build_arg_parser()
        ns = ap.parse_args([
            "a.pth", "b.pth",
            "--c-puct", "1.0", "--c-puct-b", "1.745",
            "--policy-temp", "1.3", "--policy-temp-b", "1.0",
            "--q-fpu-weight", "0.4", "--q-fpu-weight-b", "0.0",
        ])
        self.assertAlmostEqual(ns.c_puct, 1.0)
        self.assertAlmostEqual(ns.c_puct_b, 1.745)
        self.assertAlmostEqual(ns.policy_temp, 1.3)
        self.assertAlmostEqual(ns.policy_temp_b, 1.0)
        self.assertAlmostEqual(ns.q_fpu_weight, 0.4)
        self.assertAlmostEqual(ns.q_fpu_weight_b, 0.0)

    def test_balanced_sampling_cache_hit_and_invalidation(self):
        buf = train.ReplayBuffer(200)
        buf.push(self.make_samples())

        idx1 = buf.sample_balanced_indices(120)
        cached = buf._val_bins_cache
        self.assertIsNotNone(cached)
        idx2 = buf.sample_balanced_indices(120)
        self.assertIs(buf._val_bins_cache, cached)
        self.assertEqual(len(idx1), 120)
        self.assertEqual(len(idx2), 120)

        # Invalidate via push()
        extra = [
            (
                np.zeros(11120, dtype=np.float16),
                (np.array([0], dtype=np.int16), np.array([1.0], dtype=np.float16)),
                1.0, 0.0, -1, -1.0,
            )
            for _ in range(10)
        ]
        buf.push(extra)
        self.assertIsNone(buf._val_bins_cache)
        idx3 = buf.sample_balanced_indices(120)
        self.assertEqual(len(idx3), 120)
        self.assertIsNotNone(buf._val_bins_cache)

        # Invalidate via rebuild_val_arr()
        buf.rebuild_val_arr()
        self.assertIsNone(buf._val_bins_cache)

        # Invalidate via data setter (including empty list)
        buf.sample_balanced_indices(60)
        self.assertIsNotNone(buf._val_bins_cache)
        buf.data = []
        self.assertIsNone(buf._val_bins_cache)
        self.assertEqual(len(buf.sample_balanced_indices(10)), 0)

        # Invalidate via load_npz()
        buf.push(self.make_samples())
        buf.sample_balanced_indices(60)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "buf.npz")
            buf.save_npz(path)
            buf.sample_balanced_indices(60)
            self.assertIsNotNone(buf._val_bins_cache)
            buf.load_npz(path)
            self.assertIsNone(buf._val_bins_cache)
            idx4 = buf.sample_balanced_indices(90)
            self.assertEqual(len(idx4), 90)
            self.assertTrue(np.all(idx4 < len(buf)))

    def test_get_opening_lines_cached_and_deduplicated(self):
        from capablanca_engine import CapablancaEngine

        train._OPENING_LINES_CACHE.clear()
        l1 = train._get_opening_lines(1)
        l1_again = train._get_opening_lines(1)
        self.assertIs(l1, l1_again)
        self.assertEqual(len(l1), 28)

        l2 = train._get_opening_lines(2)
        self.assertEqual(len(l2), 784)

        l3 = train._get_opening_lines(3)
        # 28 * 28 = 784 positions at ply 2, ~22k+ raw lines at ply 3 before transposition dedup
        self.assertGreater(len(l3), 1000)
        self.assertLess(len(l3), 21000)
        hashes = set()
        for seq in l3[:200]:
            e = CapablancaEngine()
            for mv in seq:
                self.assertTrue(e.make_move_int(mv))
            hashes.add(e.position_hash())
        self.assertEqual(len(hashes), 200)

    def test_archive_boards_policy_and_position_keys_across_shards(self):
        import archive

        board_len = archive.FB_BOARD_LEN
        expected_boards = []
        expected_pols = []

        with tempfile.TemporaryDirectory() as tmp:
            for shard_id in range(1, 4):
                w = archive.ArchiveWriter(tmp, shard_id, board_len)
                g = w.add_game(result=1, plies=2, term=archive.TERM_MATE,
                               playthrough=0, resign_ply=-1)
                for p in range(2):
                    row_idx = (shard_id - 1) * 2 + p
                    b = np.zeros(board_len, dtype=np.float16)
                    b[row_idx * 10 + 1] = np.float16(1.0)
                    pi = np.array([row_idx + 1, row_idx + 10], dtype=np.int16)
                    pv = np.array([0.75, 0.25], dtype=np.float16)
                    w.add_position(b, pi, pv, game=g, ply=p, side=p % 2,
                                   full=True, root_q=0.5, root_d=0.0,
                                   move=row_idx + 1, move_raw=row_idx + 1)
                    expected_boards.append(b)
                    expected_pols.append((pi, pv))
                w.close()

            ar = archive.Archive(tmp)
            # Empty mask
            empty_mask = np.zeros(6, dtype=bool)
            self.assertEqual(ar.boards(empty_mask).shape, (0, board_len))
            self.assertEqual(ar.policy(empty_mask), [])

            # Partial cross-shard mask
            mask = np.array([True, False, True, True, False, True], dtype=bool)
            sel_indices = np.flatnonzero(mask)
            got_boards = ar.boards(mask, batch=2)
            self.assertEqual(got_boards.shape, (len(sel_indices), board_len))
            for out_i, row_i in enumerate(sel_indices):
                np.testing.assert_array_equal(got_boards[out_i], expected_boards[row_i])

            got_pols = ar.policy(mask)
            self.assertEqual(len(got_pols), len(sel_indices))
            for out_i, row_i in enumerate(sel_indices):
                np.testing.assert_array_equal(got_pols[out_i][0], expected_pols[row_i][0])
                np.testing.assert_array_equal(got_pols[out_i][1], expected_pols[row_i][1])

            idx_all, keys_all = ar.position_keys()
            np.testing.assert_array_equal(idx_all, np.arange(6))
            self.assertEqual(len(set(keys_all.tolist())), 6)
            idx_sub, keys_sub = ar.position_keys(mask)
            np.testing.assert_array_equal(idx_sub, sel_indices)
            np.testing.assert_array_equal(keys_sub, keys_all[sel_indices])

    def test_new_arch_features_forward_and_roundtrip(self):
        configs = [
            dict(num_channels=16, num_res_blocks=2, num_transformer_blocks=2, transformer_heads=4,
                 attn_policy=True, smolgen_dim=8, smolgen_mode="reachable"),
            dict(num_channels=16, num_res_blocks=2, num_transformer_blocks=2, transformer_heads=4,
                 attn_policy=True, smolgen_dim=8, smolgen_mode="lowrank", ray_scan=True,
                 attn_value_head=True, wide_value=True, enable_attack_head=True,
                 enable_hl_gauss_value=True, enable_q_head=True),
            dict(num_channels=16, num_res_blocks=2, num_transformer_blocks=2, transformer_heads=4,
                 attn_policy=True, kv_heads=2, ffn_mult=4, ffn_mult_schedule="pyramid",
                 swiglu=True, interleave_conv=True, ray_scan=True),
            dict(num_channels=16, num_res_blocks=2, num_transformer_blocks=4, transformer_heads=4,
                 attn_policy=True, loop_blocks=2, early_exit_layer=2),
        ]
        x = torch.randn(2, 139, 8, 10)
        for kw in configs:
            net = CapablancaNet(enable_mlh=True, enable_future=False, **kw).train()
            p, w, m, _, aux = net(x, return_aux=True)
            self.assertEqual(p.shape, (2, 7000))
            self.assertEqual(w.shape, (2, 3))
            self.assertTrue(torch.isfinite(p).all() and torch.isfinite(w).all())
            if kw.get("enable_attack_head"):
                self.assertEqual(aux["attack"].shape, (2, 2, 8, 10))
            if kw.get("enable_hl_gauss_value"):
                self.assertEqual(aux["hl_gauss"].shape, (2, 21))
            if kw.get("enable_q_head"):
                self.assertEqual(aux["q_move"].shape, (2, 7000))
            if kw.get("early_exit_layer", 0) > 0:
                self.assertEqual(aux["early_policy"].shape, (2, 7000))
                self.assertEqual(aux["early_wdl"].shape, (2, 3))
                ep, ew, em, _ = net(x, exit_early=True)
                self.assertEqual(ep.shape, (2, 7000))
                self.assertEqual(ew.shape, (2, 3))
                self.assertIsNone(em)

            rebuilt, sd = build_net_from_state_dict(net.state_dict())
            self.assertEqual(architecture_dict(rebuilt), architecture_dict(net))
            res = rebuilt.load_state_dict(sd, strict=False)
            self.assertFalse(res.missing_keys)
            self.assertFalse(res.unexpected_keys)

            if torch.cuda.is_available():
                net_gpu = net.cuda().eval()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pg, wg, _, _ = net_gpu(x.cuda())
                self.assertTrue(torch.isfinite(pg).all() and torch.isfinite(wg).all())

    def test_attack_maps_gpu_matches_independent_rules(self):
        from capablanca_engine import CapablancaEngine
        from model import compute_attack_maps_gpu

        def ref_canonical_attacks(board_planes):
            # board_planes: (16, 8, 10), planes 0..7 = us (pawns +r), 8..15 = them (pawns -r)
            occ = board_planes.sum(axis=0) > 0.5
            att = np.zeros((2, 8, 10), dtype=np.float32)
            kn_d = ((1, 2), (1, -2), (-1, 2), (-1, -2), (2, 1), (2, -1), (-2, 1), (-2, -1))
            diag_d = ((1, 1), (1, -1), (-1, 1), (-1, -1))
            orth_d = ((1, 0), (-1, 0), (0, 1), (0, -1))
            for side_idx, (base, pdr) in enumerate(((0, 1), (8, -1))):
                for r in range(8):
                    for f in range(10):
                        for pt in range(8):
                            if board_planes[base + pt, r, f] <= 0.5:
                                continue
                            if pt == 0:
                                for df in (-1, 1):
                                    nr, nf = r + pdr, f + df
                                    if 0 <= nr < 8 and 0 <= nf < 10:
                                        att[side_idx, nr, nf] = 1.0
                            if pt in (1, 5, 6):
                                for dr, df in kn_d:
                                    nr, nf = r + dr, f + df
                                    if 0 <= nr < 8 and 0 <= nf < 10:
                                        att[side_idx, nr, nf] = 1.0
                            if pt in (2, 4, 5):
                                for dr, df in diag_d:
                                    nr, nf = r + dr, f + df
                                    while 0 <= nr < 8 and 0 <= nf < 10:
                                        att[side_idx, nr, nf] = 1.0
                                        if occ[nr, nf]:
                                            break
                                        nr += dr
                                        nf += df
                            if pt in (3, 4, 6):
                                for dr, df in orth_d:
                                    nr, nf = r + dr, f + df
                                    while 0 <= nr < 8 and 0 <= nf < 10:
                                        att[side_idx, nr, nf] = 1.0
                                        if occ[nr, nf]:
                                            break
                                        nr += dr
                                        nf += df
                            if pt == 7:
                                for dr in (-1, 0, 1):
                                    for df in (-1, 0, 1):
                                        if dr == 0 and df == 0:
                                            continue
                                        nr, nf = r + dr, f + df
                                        if 0 <= nr < 8 and 0 <= nf < 10:
                                            att[side_idx, nr, nf] = 1.0
            return att

        rng = random.Random(12345)
        boards = []
        refs = []
        eng = CapablancaEngine()
        for ply in range(60):
            if eng.is_game_over():
                eng = CapablancaEngine()
            t = np.asarray(eng.get_board_tensor(), dtype=np.float32).reshape(139, 8, 10)
            boards.append(t)
            refs.append(ref_canonical_attacks(t[:16]))
            legal = eng.get_legal_moves_int()
            eng.make_move_int(rng.choice(legal))

        gpu_att = compute_attack_maps_gpu(torch.from_numpy(np.stack(boards))).numpy()
        np.testing.assert_array_equal(gpu_att, np.stack(refs))

    def test_chess_ray_mix_triton_forward_backward_parity(self):
        from model import ChessRayMix, TRITON_AVAILABLE

        if not (torch.cuda.is_available() and TRITON_AVAILABLE):
            self.skipTest("CUDA + Triton required")

        dev = torch.device("cuda")
        torch.manual_seed(777)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_prec = torch.get_float32_matmul_precision()
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
            for d_model in (128, 384):
                mod = ChessRayMix(d_model).to(dev)
                with torch.no_grad():
                    mod.out_proj.weight.normal_(std=0.02)
                    mod.gate_proj.bias.uniform_(-1.0, 1.0)

                for dtype, atol, rtol in (
                    (torch.float32, 1e-5, 1e-4),
                    (torch.bfloat16, 2e-2, 2e-2),
                ):
                    mod = mod.to(dtype)
                    x0 = torch.randn(4, 80, d_model, device=dev, dtype=dtype)
                    w_out = torch.randn(4, 80, d_model, device=dev, dtype=dtype)

                    mod.zero_grad(set_to_none=True)
                    mod.use_triton = False
                    x_ref = x0.detach().clone().requires_grad_(True)
                    y_ref = mod._forward_reference(x_ref)
                    (y_ref * w_out).mean().backward()
                    grads_ref = {n: p.grad.detach().clone() for n, p in mod.named_parameters()}
                    dx_ref = x_ref.grad.detach().clone()

                    mod.zero_grad(set_to_none=True)
                    mod.use_triton = True
                    x_tri = x0.detach().clone().requires_grad_(True)
                    y_tri = mod(x_tri)
                    (y_tri * w_out).mean().backward()
                    grads_tri = {n: p.grad.detach().clone() for n, p in mod.named_parameters()}
                    dx_tri = x_tri.grad.detach().clone()

                    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)
                    torch.testing.assert_close(dx_tri, dx_ref, atol=atol, rtol=rtol)
                    for n in grads_ref:
                        torch.testing.assert_close(grads_tri[n], grads_ref[n], atol=atol, rtol=rtol)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.set_float32_matmul_precision(prev_prec)

    def test_chess_ray_mix_triton_torch_compile_fullgraph(self):
        from model import CapablancaNet, ChessRayMix, TRITON_AVAILABLE

        if not (torch.cuda.is_available() and TRITON_AVAILABLE):
            self.skipTest("CUDA + Triton required")

        dev = torch.device("cuda")
        torch.manual_seed(888)
        mod = ChessRayMix(384).to(dev)
        with torch.no_grad():
            mod.out_proj.weight.normal_(std=0.02)

        x0 = torch.randn(8, 80, 384, device=dev)
        w_out = torch.randn(8, 80, 384, device=dev)

        x_ref = x0.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_ref = mod._forward_reference(x_ref)
        (y_ref.float() * w_out).sum().backward()
        dx_ref = x_ref.grad.detach().clone()
        mod.zero_grad(set_to_none=True)

        compiled_mod = torch.compile(mod, mode="default", fullgraph=True)
        x_tri = x0.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_tri = compiled_mod(x_tri)
        (y_tri.float() * w_out).sum().backward()
        torch.testing.assert_close(y_tri.float(), y_ref.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(x_tri.grad, dx_ref, atol=2e-2, rtol=2e-2)

        net = CapablancaNet(
            num_channels=128,
            num_res_blocks=2,
            num_transformer_blocks=2,
            transformer_heads=4,
            ray_scan=True,
        ).to(dev)
        net.train()
        compiled_net = torch.compile(net, mode="default")
        bx = torch.randn(4, 139, 8, 10, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p, w, _, _ = compiled_net(bx)
            loss = p.float().square().mean() + w.float().square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss).all())
        for p_param in net.parameters():
            if p_param.requires_grad:
                self.assertIsNotNone(p_param.grad)
                self.assertTrue(torch.isfinite(p_param.grad).all())

        net.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pi, wi, _, _ = compiled_net(bx)
        self.assertTrue(torch.isfinite(pi).all() and torch.isfinite(wi).all())

    def test_research_2026_arch_warmstart_and_roundtrip(self):
        from model import CapablancaNet, architecture_dict, build_net_from_state_dict

        torch.manual_seed(42)
        base = CapablancaNet(
            num_channels=64,
            num_res_blocks=2,
            num_transformer_blocks=2,
            transformer_heads=4,
            attn_policy=True,
            smolgen_dim=32,
            use_rmsnorm=True,
            qkv_bias=False,
            swiglu=True,
            qk_norm=True,
            abs_pos_embed=True,
            wide_value=True,
        ).eval()
        ext = CapablancaNet(
            num_channels=64,
            num_res_blocks=2,
            num_transformer_blocks=2,
            transformer_heads=4,
            attn_policy=True,
            smolgen_dim=32,
            use_rmsnorm=True,
            qkv_bias=False,
            swiglu=True,
            qk_norm=True,
            abs_pos_embed=True,
            wide_value=True,
            canon_layers=True,
            enable_optimistic_policy=True,
            enable_value_error_head=True,
        )
        ext.load_state_dict(base.state_dict(), strict=False)
        ext.eval()

        x = torch.randn(3, 139, 8, 10)
        with torch.no_grad():
            p0, w0, _, _ = base(x)
            ext.policy_optimism = 0.5
            p1, w1, _, _, aux = ext(x, return_aux=True)
        torch.testing.assert_close(p1, p0, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(w1, w0, atol=1e-6, rtol=1e-6)
        self.assertEqual(aux["opt_policy"].shape, (3, 7000))
        self.assertEqual(aux["value_err"].shape, (3, 1))

        ext.train()
        ext.zero_grad(set_to_none=True)
        pt, wt, _, _, aux_t = ext(x, return_aux=True)
        loss = pt.square().mean() + wt.square().mean() + aux_t["opt_policy"].square().mean() + aux_t["value_err"].square().mean()
        loss.backward()
        for name, param in ext.named_parameters():
            if param.requires_grad and ("canon_" in name or "opt_policy_head" in name or "value_error_head" in name):
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
        self.assertGreater(ext.opt_policy_head.k_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(ext.transformer_blocks[0].canon_attn.conv.weight.grad.abs().sum().item(), 0.0)

        rebuilt, sd = build_net_from_state_dict(ext.state_dict())
        self.assertEqual(architecture_dict(rebuilt), architecture_dict(ext))
        res = rebuilt.load_state_dict(sd, strict=False)
        self.assertFalse(res.missing_keys)
        self.assertFalse(res.unexpected_keys)

    def test_spectral_clip_reduces_top_singular_value(self):
        from train import apply_spectral_clip

        torch.manual_seed(99)
        lin = torch.nn.Linear(64, 64, bias=False)
        with torch.no_grad():
            w = torch.eye(64) * 0.2
            w[0, 0] = 20.0
            lin.weight.copy_(w)

        def top_ratio(mat):
            s = torch.linalg.svdvals(mat.float())
            s_rms = mat.float().norm() / (min(mat.shape) ** 0.5)
            return float(s[0] / s_rms)

        r_before = top_ratio(lin.weight)
        mean_r = apply_spectral_clip(lin, max_ratio=2.5, strength=0.5, power_iters=3)
        r_after = top_ratio(lin.weight)
        self.assertGreater(r_before, 5.0)
        self.assertGreater(mean_r, 5.0)
        self.assertLess(r_after, r_before)
        torch.testing.assert_close(lin.weight.diag()[1:], torch.full((63,), 0.2), atol=1e-3, rtol=1e-3)

    def test_blunder_replay_prioritizes_turning_points(self):
        from train import ReplayBuffer

        buf = ReplayBuffer(32)
        board = np.zeros(ReplayBuffer.BOARD_LEN, dtype=np.float16)
        pol = (np.array([0], dtype=np.int16), np.array([1.0], dtype=np.float16))
        samples = []
        # Flat game: steady side-alternating values (+0.1, -0.1, +0.1, ...) -> jump ~ 0
        for ply in range(10):
            v = 0.1 if ply % 2 == 0 else -0.1
            samples.append([board, pol, v, float(20 - ply) / 200.0, -1, 0.0])
        # Sharp turning point between index 10 and 11: +0.2 followed by +0.9 (value flips -> |v_t + v_{t+1}| = 1.1)
        samples.append([board, pol, 0.2, 10.0 / 200.0, -1, 0.0])
        samples.append([board, pol, 0.9, 9.0 / 200.0, -1, 0.0])
        buf.push(samples)

        np.random.seed(123)
        drawn = buf.sample_blunder_indices(6000, alpha=0.8)
        count_turn = int((drawn == 10).sum())
        count_flat = int((drawn == 2).sum())
        self.assertGreater(count_turn, count_flat * 4)

        # Invalidate cache on _store / push
        self.assertIsNotNone(buf._blunder_probs_cache)
        buf.push([[board, pol, 0.0, 8.0 / 200.0, -1, 0.0]])
        self.assertIsNone(buf._blunder_probs_cache)

    def test_mtp_head_zero_inference_and_training_flow(self):
        import torch.nn.functional as F
        from model import CapablancaNet, architecture_dict, build_net_from_state_dict
        from train import ReplayBuffer, _FLIP_POLICY_IDX

        self.assertTrue(np.array_equal(_FLIP_POLICY_IDX[_FLIP_POLICY_IDX], np.arange(7000)))
        self.assertEqual(int(_FLIP_POLICY_IDX[0 * 80 + 10]), 70 * 80 + 60)
        self.assertEqual(int(_FLIP_POLICY_IDX[6405]), 6405)

        buf = ReplayBuffer(8)
        board = np.zeros(ReplayBuffer.BOARD_LEN, dtype=np.float16)
        game1 = [
            [board, (np.array([5], dtype=np.int16), np.array([1.0], dtype=np.float16)), 0.1, 20.0 / 200.0, -1, 0.0],
            [board, (np.array([0 * 80 + 10], dtype=np.int16), np.array([1.0], dtype=np.float16)), -0.1, 19.0 / 200.0, -1, 0.0],
            [board, (np.array([1234], dtype=np.int16), np.array([1.0], dtype=np.float16)), 0.2, 18.0 / 200.0, -1, 0.0],
            [board, (np.array([77], dtype=np.int16), np.array([1.0], dtype=np.float16)), -0.2, 17.0 / 200.0, -1, 0.0],
        ]
        game2 = [
            [board, (np.array([99], dtype=np.int16), np.array([1.0], dtype=np.float16)), 0.0, 30.0 / 200.0, -1, 0.0],
            [board, (np.array([100], dtype=np.int16), np.array([1.0], dtype=np.float16)), 0.0, 29.0 / 200.0, -1, 0.0],
        ]
        buf.push(game1 + game2)

        rp, rm, fp, fm = buf.collate_mtp_targets(np.array([0, 2, 3, 5]), torch.device("cpu"))
        self.assertEqual(rm.tolist(), [True, True, False, False])
        self.assertEqual(fm.tolist(), [True, False, False, False])
        self.assertAlmostEqual(float(rp[0, 70 * 80 + 60]), 1.0, places=5)
        self.assertAlmostEqual(float(fp[0, 1234]), 1.0, places=5)

        torch.manual_seed(17)
        base = CapablancaNet(
            num_channels=32, num_res_blocks=1, num_transformer_blocks=1,
            transformer_heads=4, enable_future=False, attn_policy=True,
            smolgen_dim=8, use_rmsnorm=True, qk_norm=True, swiglu=True,
        )
        ext = CapablancaNet(
            num_channels=32, num_res_blocks=1, num_transformer_blocks=1,
            transformer_heads=4, enable_future=False, attn_policy=True,
            smolgen_dim=8, use_rmsnorm=True, qk_norm=True, swiglu=True,
            enable_mtp=True,
        )
        ext.load_state_dict(base.state_dict(), strict=False)
        base.eval()
        ext.eval()
        x = torch.randn(4, 139, 8, 10)
        with torch.no_grad():
            p0, w0, _, _ = base(x)
            p1, w1, _, _ = ext(x)
        torch.testing.assert_close(p1, p0, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(w1, w0, atol=1e-6, rtol=1e-6)

        ext.train()
        ext.zero_grad(set_to_none=True)
        pt, _, _, _, aux = ext.forward_with_aux(x)
        move_t = F.softmax(pt.detach(), dim=-1)
        r_log, f_log = ext.mtp_head(aux["mtp_tokens"], move_t, rp)
        loss = r_log.square().mean() + f_log.square().mean()
        loss.backward()
        self.assertGreater(ext.mtp_head.head1.q_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(ext.mtp_head.head2.q_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(ext.transformer_blocks[0].attn.qkv.weight.grad.abs().sum().item(), 0.0)

        rebuilt, sd = build_net_from_state_dict(ext.state_dict())
        self.assertEqual(architecture_dict(rebuilt), architecture_dict(ext))
        res = rebuilt.load_state_dict(sd, strict=False)
        self.assertFalse(res.missing_keys)
        self.assertFalse(res.unexpected_keys)

    def test_smolgen_rpb_attn_triton_parity(self):
        from smolgen_attn_triton import (
            TRITON_ATTN_AVAILABLE,
            smolgen_rpb_attn_op,
            smolgen_rpb_attn_ref,
        )

        # CPU reference shape & finite check always runs
        torch.manual_seed(55)
        q_c = torch.randn(2, 4, 80, 32)
        k_c = torch.randn(2, 4, 80, 32)
        v_c = torch.randn(2, 4, 80, 32)
        r_c = torch.randn(4, 80, 80) * 0.1
        s_c = torch.randn(2, 4, 80, 80) * 0.1
        out_c = smolgen_rpb_attn_ref(q_c, k_c, v_c, r_c, s_c, True)
        self.assertEqual(out_c.shape, (2, 4, 80, 32))
        self.assertTrue(torch.isfinite(out_c).all())

        if not (torch.cuda.is_available() and TRITON_ATTN_AVAILABLE and smolgen_rpb_attn_op is not None):
            self.skipTest("CUDA + Triton required")
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < int(1.5 * 1024 ** 3):
            self.skipTest(f"Insufficient free VRAM ({free_bytes / (1024**3):.2f} GiB < 1.50 GiB)")

        dev = torch.device("cuda")
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_prec = torch.get_float32_matmul_precision()
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
            for has_sm in (True, False):
                for dtype, atol, rtol in (
                    (torch.float32, 1e-4, 1e-4),
                    (torch.bfloat16, 2e-2, 2e-2),
                ):
                    q0 = torch.randn(4, 12, 80, 32, device=dev, dtype=dtype)
                    k0 = torch.randn(4, 12, 80, 32, device=dev, dtype=dtype)
                    v0 = torch.randn(4, 12, 80, 32, device=dev, dtype=dtype)
                    r0 = (torch.randn(12, 80, 80, device=dev, dtype=torch.float32) * 0.1)
                    s0 = (torch.randn(4, 12, 80, 80, device=dev, dtype=dtype) * 0.1) if has_sm else torch.empty((1, 1, 1, 1), device=dev, dtype=dtype)
                    w_out = torch.randn(4, 12, 80, 32, device=dev, dtype=dtype)

                    qr, kr, vr, rr = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, r0)]
                    sr = s0.detach().clone().requires_grad_(has_sm)
                    yr = smolgen_rpb_attn_ref(qr, kr, vr, rr, sr, has_sm)
                    (yr * w_out).mean().backward()

                    qt, kt, vt, rt = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, r0)]
                    st = s0.detach().clone().requires_grad_(has_sm)
                    yt = smolgen_rpb_attn_op(qt, kt, vt, rt, st, has_sm)
                    (yt * w_out).mean().backward()

                    torch.testing.assert_close(yt, yr, atol=atol, rtol=rtol)
                    torch.testing.assert_close(qt.grad, qr.grad, atol=atol, rtol=rtol)
                    torch.testing.assert_close(kt.grad, kr.grad, atol=atol, rtol=rtol)
                    torch.testing.assert_close(vt.grad, vr.grad, atol=atol, rtol=rtol)
                    torch.testing.assert_close(rt.grad, rr.grad, atol=atol, rtol=rtol)
                    if has_sm:
                        torch.testing.assert_close(st.grad, sr.grad, atol=atol, rtol=rtol)

            # torch.compile fullgraph check on bf16
            qc = torch.randn(4, 12, 80, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kc = torch.randn(4, 12, 80, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
            vc = torch.randn(4, 12, 80, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
            rc = torch.randn(12, 80, 80, device=dev, dtype=torch.float32, requires_grad=True)
            sc = torch.randn(4, 12, 80, 80, device=dev, dtype=torch.bfloat16, requires_grad=True)
            compiled = torch.compile(smolgen_rpb_attn_op, fullgraph=True)
            yc = compiled(qc, kc, vc, rc, sc, True)
            yc.mean().backward()
            self.assertTrue(torch.isfinite(qc.grad).all())
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.set_float32_matmul_precision(prev_prec)

    def test_kl_anchor_loads_older_arch_on_warmstart(self):
        from model import CapablancaNet, build_net_from_state_dict

        base = CapablancaNet(
            num_channels=32, num_res_blocks=1, num_transformer_blocks=1,
            transformer_heads=4, enable_future=False, attn_policy=True,
            smolgen_dim=8, use_rmsnorm=True, qk_norm=True, swiglu=True,
        )
        kl_net, kl_sd = build_net_from_state_dict(base.state_dict())
        kl_net.load_state_dict(kl_sd, strict=True)
        kl_net.eval()

        warm = CapablancaNet(
            num_channels=32, num_res_blocks=1, num_transformer_blocks=1,
            transformer_heads=4, enable_future=False, attn_policy=True,
            smolgen_dim=8, use_rmsnorm=True, qk_norm=True, swiglu=True,
            enable_mtp=True, enable_optimistic_policy=True, enable_value_error_head=True,
        )
        warm.load_state_dict(base.state_dict(), strict=False)
        x = torch.randn(2, 139, 8, 10)
        with torch.no_grad():
            p0, w0, _, _ = kl_net(x)
            p1, w1, _, _ = warm(x)
        torch.testing.assert_close(p1, p0, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(w1, w0, atol=1e-6, rtol=1e-6)

    def test_q_move_fast_path_and_mcts_integration(self):
        from model import CapablancaNet
        from mcts import UltraFastMCTS
        from capablanca_engine import CapablancaEngine

        net = CapablancaNet(
            num_channels=16, num_res_blocks=1, num_transformer_blocks=1,
            transformer_heads=4, enable_future=False, attn_policy=True,
            smolgen_dim=8, use_rmsnorm=True, qk_norm=True, swiglu=True,
            enable_q_head=True, enable_attack_head=True, enable_hl_gauss_value=True,
        ).eval()
        x = torch.randn(2, 139, 8, 10)
        with torch.no_grad():
            p, w, m, f, extra = net(x, return_q_move=True)
        self.assertEqual(p.shape, (2, 7000))
        self.assertEqual(w.shape, (2, 3))
        self.assertIsInstance(extra, dict)
        self.assertEqual(extra["q_move"].shape, (2, 7000))
        self.assertNotIn("attack", extra)
        self.assertNotIn("hl_gauss", extra)

        # Verify ReplayBuffer lazy pol_q storage & collation
        buf = train.ReplayBuffer(16)
        b_arr = np.zeros(11120, dtype=np.float32)
        s_with_q = train.pack_sample_sparse(
            b_arr,
            (np.array([0, 1], dtype=np.int16), np.array([0.7, 0.3], dtype=np.float16)),
            0.5, 0.1, -1, -1.0, np.array([0, 1], dtype=np.int16),
            np.array([0.6, np.nan], dtype=np.float16),
        )
        s_without_q = train.pack_sample_sparse(
            b_arr,
            (np.array([2], dtype=np.int16), np.array([1.0], dtype=np.float16)),
            -0.2, 0.1, -1, -1.0, np.array([2], dtype=np.int16),
        )
        buf.push([s_with_q, s_without_q])
        q_tgt, q_mask = buf.collate_q_targets([0, 1], "cpu")
        self.assertTrue(bool(q_mask[0, 0].item()))
        self.assertFalse(bool(q_mask[0, 1].item()))
        self.assertFalse(bool(q_mask[1].any().item()))
        self.assertAlmostEqual(float(q_tgt[0, 0].item()), 0.6, places=2)

        # Verify UltraFastMCTS runs end-to-end with q_fpu_weight > 0 (CPU, nn_cache=True)
        mcts = UltraFastMCTS(
            net, torch.device("cpu"), batch_size=1, parallel_sims=2,
            add_dirichlet=False, nn_cache=True, q_fpu_weight=0.5,
            bf16_weights=False, compile_mode=None,
        )
        self.assertTrue(mcts._use_q_move)
        eng = CapablancaEngine()
        pols = mcts.search_games([eng], 6)
        self.assertEqual(len(pols), 1)
        self.assertAlmostEqual(float(pols[0].sum()), 1.0, places=4)

    def test_los_xray_encoder_matches_independent_ray_walk(self):
        from capablanca_engine import CapablancaEngine
        from model import LosXRayEncoder

        def ref_los_xray(board_planes):
            occ = (board_planes[:16] > 0.5).any(axis=0)  # (8, 10)
            out = np.zeros((4, 80, 80), dtype=np.float32)
            orth = ((1, 0), (-1, 0), (0, 1), (0, -1))
            diag = ((1, 1), (1, -1), (-1, 1), (-1, -1))
            for r in range(8):
                for f in range(10):
                    i = r * 10 + f
                    for base_ch, dirs in ((0, orth), (1, diag)):
                        for dr, df in dirs:
                            nr, nf = r + dr, f + df
                            blockers = 0
                            while 0 <= nr < 8 and 0 <= nf < 10:
                                j = nr * 10 + nf
                                if blockers == 0:
                                    out[base_ch, i, j] = 1.0
                                elif blockers == 1:
                                    out[base_ch + 2, i, j] = 1.0
                                else:
                                    break
                                if occ[nr, nf]:
                                    blockers += 1
                                nr += dr
                                nf += df
            return out

        rng = random.Random(2026)
        boards = []
        refs = []
        eng = CapablancaEngine()
        for _ in range(25):
            if eng.is_game_over():
                eng = CapablancaEngine()
            t = np.asarray(eng.get_board_tensor(), dtype=np.float32).reshape(139, 8, 10)
            boards.append(t)
            refs.append(ref_los_xray(t))
            eng.make_move_int(rng.choice(eng.get_legal_moves_int()))

        enc = LosXRayEncoder(8, 10)
        self.assertEqual(len(enc.state_dict()), 0)
        got = enc(torch.from_numpy(np.stack(boards)), torch.float32).numpy()
        np.testing.assert_array_equal(got, np.stack(refs))

    def test_los_bias_warm_start_identity_grad_and_roundtrip(self):
        from model import describe_arch

        torch.manual_seed(7)
        base = tiny_net(
            num_channels=16, num_res_blocks=1, num_transformer_blocks=2,
            transformer_heads=4, smolgen_dim=8, num_registers=2,
        ).eval()
        los = tiny_net(
            num_channels=16, num_res_blocks=1, num_transformer_blocks=2,
            transformer_heads=4, smolgen_dim=8, num_registers=2, los_bias=True,
        ).eval()
        los.load_state_dict(base.state_dict(), strict=False)

        x = torch.zeros(2, 139, 8, 10)
        x[:, 0, 1, :] = 1.0
        x[:, 3, 0, 0] = 1.0
        x[:, 15, 7, 5] = 1.0

        with torch.no_grad():
            p0, w0, _, _ = base(x)
            p1, w1, _, _ = los(x)
        self.assertLess(float((p0 - p1).abs().max()), 1e-5)
        self.assertLess(float((w0 - w1).abs().max()), 1e-5)

        los.train()
        p, w, _, _ = los(x)
        (p.square().mean() + w.square().mean()).backward()
        for blk in los.transformer_blocks:
            g = blk.attn.los_bias_weight.grad
            self.assertIsNotNone(g)
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(float(g.abs().max()), 0.0)

        rebuilt, sd = build_net_from_state_dict(los.state_dict())
        self.assertTrue(rebuilt.los_bias)
        self.assertEqual(architecture_dict(rebuilt), architecture_dict(los))
        self.assertEqual(architecture_hash(architecture_dict(rebuilt)),
                         architecture_hash(architecture_dict(los)))
        self.assertIn("los-bias", describe_arch(rebuilt))
        res = rebuilt.load_state_dict(sd, strict=False)
        self.assertEqual(res.missing_keys, [])
        self.assertEqual(res.unexpected_keys, [])

        # Config + Muon routing (los_bias_weight must stay in AdamW, not Muon)
        cfg = train.Config(
            num_channels=16, num_res_blocks=1, num_transformer_blocks=1,
            transformer_heads=4, los_bias=True, optimizer="muon",
        )
        net_cfg = CapablancaNet(**cfg.model_kwargs())
        self.assertTrue(net_cfg.los_bias)
        opt = train.build_optimizer(net_cfg, cfg, torch.device("cpu"))
        muon_ids = {id(p) for p in opt.opts[1].param_groups[0]["params"]}
        self.assertNotIn(id(net_cfg.transformer_blocks[0].attn.los_bias_weight), muon_ids)

    def test_los_bias_cuda_bf16_and_compile(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        dev = torch.device("cuda")
        net = tiny_net(
            num_channels=32, num_res_blocks=1, num_transformer_blocks=2,
            transformer_heads=4, smolgen_dim=8, ray_scan=True, los_bias=True,
        ).to(dev)
        x = torch.zeros(4, 139, 8, 10, device=dev)
        x[:, 0, 1, :] = 1.0
        x[:, 4, 0, 4] = 1.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p, w, _, _ = net(x)
            loss = p.square().mean() + w.square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(p).all() and torch.isfinite(w).all())
        self.assertGreater(float(net.transformer_blocks[0].attn.los_bias_weight.grad.abs().max()), 0.0)

        net.eval()
        compiled = torch.compile(net, mode="default", fullgraph=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pc, wc, _, _ = compiled(x)
        self.assertTrue(torch.isfinite(pc).all() and torch.isfinite(wc).all())

    def test_android_opening_theory_moves_are_legal(self):
        import re
        from capablanca_engine import CapablancaEngine
        from archive import move_to_uci

        theory_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "mobile", "app", "src", "main", "java", "com", "capablanca",
            "chess", "engine", "OpeningTheory.kt",
        )
        with open(theory_path, encoding="utf-8") as f:
            txt = f.read()
        blocks = re.findall(r"(?<!class )OpeningEntry\((.*?)\n\s*\)", txt, re.S)
        self.assertGreaterEqual(len(blocks), 20)
        fens = {
            "CAPABLANCA": "rnabqkbcnr/pppppppppp/10/10/10/10/PPPPPPPPPP/RNABQKBCNR w KQkq - 0 1",
            "GOTHIC": "rnbqckabnr/pppppppppp/10/10/10/10/PPPPPPPPPP/RNBQCKABNR w KQkq - 0 1",
        }
        seen_codes = set()
        for blk in blocks:
            code = re.search(r'code\s*=\s*"([^"]+)"', blk).group(1)
            self.assertNotIn(code, seen_codes)
            seen_codes.add(code)
            variant = re.search(r"variant\s*=\s*Variant\.(\w+)", blk).group(1)
            mvs_raw = re.search(r"movesUci\s*=\s*listOf\(([^)]+)\)", blk).group(1)
            mvs = re.findall(r'"([a-j][1-8][a-j][1-8][qrbnac]?)"', mvs_raw)
            key_ply = int(re.search(r"keyPly\s*=\s*(\d+)", blk).group(1))
            self.assertGreaterEqual(len(mvs), 6, code)
            self.assertTrue(1 <= key_ply <= len(mvs), code)
            eng = CapablancaEngine.from_fen(fens[variant])
            for ply, u in enumerate(mvs):
                legal = {move_to_uci(m): m for m in eng.get_legal_moves_int()}
                self.assertIn(u, legal, f"{code} ply {ply}: illegal move {u}")
                eng.make_move_int(legal[u])

    def test_desktop_opening_theory_matches_android(self):
        import re

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        kt_path = os.path.join(
            root, "mobile", "app", "src", "main", "java", "com", "capablanca",
            "chess", "engine", "OpeningTheory.kt",
        )
        cpp_path = os.path.join(root, "native", "src", "openingtheory.cpp")
        with open(kt_path, encoding="utf-8") as f:
            kt_txt = f.read()
        with open(cpp_path, encoding="utf-8") as f:
            cpp_txt = f.read()

        kt_blocks = re.findall(r"(?<!class )OpeningEntry\((.*?)\n\s*\)", kt_txt, re.S)
        kt_items = []
        for blk in kt_blocks:
            code = re.search(r'code\s*=\s*"([^"]+)"', blk).group(1)
            gothic = re.search(r"variant\s*=\s*Variant\.(\w+)", blk).group(1) == "GOTHIC"
            mvs = re.findall(r'"([a-j][1-8][a-j][1-8][qrbnac]?)"',
                             re.search(r"movesUci\s*=\s*listOf\(([^)]+)\)", blk).group(1))
            key_ply = int(re.search(r"keyPly\s*=\s*(\d+)", blk).group(1))
            kt_items.append((code, gothic, mvs, key_ply))

        cpp_blocks = re.findall(r"OpeningEntry\{(.*?)\n\s*\},", cpp_txt, re.S)
        cpp_items = []
        for blk in cpp_blocks:
            head = re.search(r'QStringLiteral\("([^"]+)"\),\s*(true|false),\s*TheoryCategory::\w+', blk)
            self.assertIsNotNone(head)
            code = head.group(1)
            gothic = head.group(2) == "true"
            mvs = re.findall(r'QStringLiteral\("([a-j][1-8][a-j][1-8][qrbnac]?)"\)',
                             re.search(r"QStringList\{([^}]+)\}", blk).group(1))
            key_ply = int(re.search(r"QStringList\{[^}]+\},\s*QStringLiteral\(\"[^\"]*\"\),\s*(\d+),", blk).group(1))
            cpp_items.append((code, gothic, mvs, key_ply))

        self.assertEqual(len(cpp_items), 54)
        self.assertEqual(cpp_items, kt_items)


if __name__ == "__main__":
    unittest.main()
