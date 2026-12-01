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


if __name__ == "__main__":
    unittest.main()
