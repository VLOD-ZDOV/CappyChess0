import os
import sys
import tempfile
import unittest

import onnx
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "python_src"))

import qat  # noqa: E402
from model import CapablancaNet, build_net_from_state_dict  # noqa: E402


def _tiny_net():
    return CapablancaNet(
        num_channels=32,
        num_res_blocks=2,
        num_transformer_blocks=2,
        transformer_heads=4,
        ffn_mult=2,
        enable_mlh=True,
        enable_future=False,
        qkv_bias=False,
        use_rmsnorm=True,
        qk_norm=True,
        swiglu=True,
        attn_policy=True,
        abs_pos_embed=True,
        wide_value=True,
        smolgen_dim=8,
        ray_scan=True,
        enable_value_error_head=True,
    )


class TestQAT(unittest.TestCase):
    def test_qat_linear_and_conv_ste_gradients(self):
        lin = qat.QATLinear.from_float(nn.Linear(16, 24))
        x = torch.randn(4, 16, requires_grad=True)
        y = lin(x)
        y.square().mean().backward()
        self.assertIsNotNone(lin.weight.grad)
        self.assertIsNotNone(x.grad)
        self.assertGreater(lin.weight.grad.abs().sum().item(), 0.0)
        self.assertTrue(torch.isfinite(lin.weight.grad).all())
        self.assertEqual(int(lin.act_quant.initialized.item()), 1)

        conv = qat.QATConv2d.from_float(nn.Conv2d(8, 12, 3, padding=1, bias=False))
        xc = torch.randn(2, 8, 4, 5, requires_grad=True)
        yc = conv(xc)
        yc.square().mean().backward()
        self.assertIsNotNone(conv.weight.grad)
        self.assertIsNotNone(xc.grad)
        self.assertGreater(conv.weight.grad.abs().sum().item(), 0.0)
        self.assertTrue(torch.isfinite(conv.weight.grad).all())

    def test_prepare_qat_scope_and_exclusions(self):
        net = _tiny_net()
        n = qat.prepare_qat(net)
        self.assertGreater(n, 0)
        wrapped = [name for name, m in net.named_modules() if isinstance(m, (qat.QATLinear, qat.QATConv2d))]
        self.assertTrue(any(name.startswith("res_blocks.") for name in wrapped))
        self.assertTrue(any(name.startswith("transformer_blocks.") for name in wrapped))
        for prefix in ("input_conv", "ray_blocks", "smolgen_shared", "value_head", "mlh_head", "policy_head", "value_error_head"):
            self.assertFalse(any(name.startswith(prefix) for name in wrapped), f"unexpectedly wrapped {prefix}")
        # Subclass guarantee so Muon/AdamW routing sees nn.Linear
        self.assertIsInstance(net.transformer_blocks[0].attn.qkv, nn.Linear)

    def test_calibrate_and_roundtrip_state_dict(self):
        net = _tiny_net()
        qat.prepare_qat(net)
        batches = [torch.randn(2, 139, 8, 10) for _ in range(3)]
        n_cb = qat.calibrate_qat(net, batches)
        self.assertEqual(n_cb, 3)
        for m in net.modules():
            if isinstance(m, qat.FakeQuantAct):
                self.assertEqual(int(m.initialized.item()), 1)
                self.assertFalse(m.observer_enabled)
                self.assertTrue(m.fake_quant_enabled)
                self.assertGreater(float(m.amax.item()), 0.0)

        stripped = qat.strip_qat_state_dict(net.state_dict())
        self.assertFalse(any(".act_quant." in k for k in stripped))
        plain, sd = build_net_from_state_dict(stripped)
        res = plain.load_state_dict(sd, strict=False)
        self.assertEqual(res.missing_keys, [])
        self.assertEqual(res.unexpected_keys, [])

    def test_export_qat_onnx_has_qdq_nodes(self):
        net = _tiny_net()
        qat.prepare_qat(net)
        qat.calibrate_qat(net, [torch.randn(2, 139, 8, 10)])
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "tiny_qat.onnx")
            qat.export_qat_onnx(net, out, static_batch=2, log=lambda *_: None)
            self.assertTrue(os.path.exists(out))
            model = onnx.load(out)
            onnx.checker.check_model(model)
            op_types = [n.op_type for n in model.graph.node]
            n_q = op_types.count("QuantizeLinear")
            n_dq = op_types.count("DequantizeLinear")
            self.assertGreater(n_q, 0, "expected QuantizeLinear nodes in QAT ONNX")
            self.assertEqual(n_q, n_dq)

    def test_hadamard_qat_exactness_and_outlier_reduction(self):
        torch.manual_seed(0)
        x = torch.randn(4, 256)
        rt = qat.fwht_last_dim(qat.fwht_last_dim(x))
        torch.testing.assert_close(rt, x, atol=1e-5, rtol=1e-5)

        base = nn.Linear(256, 64)
        qh = qat.QATHadamardLinear.from_float(base)
        qp = qat.QATLinear.from_float(base)
        qh.act_quant.fake_quant_enabled = False
        with torch.no_grad():
            torch.testing.assert_close(qh(x), base(x), atol=1e-4, rtol=1e-4)

        # Synthetic extreme outlier on channel 0 should hurt plain INT8 much more than Hadamard.
        xo = torch.randn(8, 256) * 0.2
        xo[:, 0] = 20.0
        with torch.no_grad():
            y_ref = base(xo)
            qh.train(True)
            qp.train(True)
            qh.act_quant.fake_quant_enabled = True
            qp.act_quant.fake_quant_enabled = True
            qh.act_quant.observer_enabled = True
            qp.act_quant.observer_enabled = True
            y_qh = qh(xo)
            y_qp = qp(xo)
        mse_h = (y_qh - y_ref).square().mean().item()
        mse_p = (y_qp - y_ref).square().mean().item()
        self.assertLess(mse_h, mse_p)


if __name__ == "__main__":
    unittest.main()
