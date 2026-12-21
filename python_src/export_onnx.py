"""Export a trained CapablancaNet checkpoint (.pth) to a self-contained ONNX
graph for GPU inference via onnxruntime.

The exported graph already applies softmax / WDL reduction, so its four outputs
are exactly what the GUI consumes: policy, value Q, draw probability D, and the
moves-left estimate M. Architecture (channels / blocks / heads) is recovered
straight from the checkpoint, so no flags are needed.

Usage:
    python export_onnx.py <checkpoint.pth[:ema]> [output.onnx] [--static-batch N]

This is a one-off, dev-side step and needs PyTorch. The GUI itself
(gui.py + onnx_engine.py) needs only onnxruntime — see the README.
"""

import argparse
import os
import sys

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import CapablancaNet


class _InferWrap(nn.Module):
    """Wraps CapablancaNet so the ONNX graph emits inference-ready tensors:
    softmaxed policy, scalar Q = P(win) - P(loss), draw prob D, moves-left M."""

    def __init__(self, net, policy_temp: float = 1.0):
        super().__init__()
        self.net = net
        self.policy_temp = float(policy_temp)

    def forward(self, x):
        policy, wdl, mlh, _ = self.net(x)        # future head is training-only
        wdl = F.softmax(wdl, dim=1)
        q = wdl[:, 0] - wdl[:, 2]
        d = wdl[:, 1]
        m = torch.sigmoid(mlh).reshape(-1) if mlh is not None \
            else torch.zeros_like(q)
        if self.policy_temp != 1.0:
            policy = policy / self.policy_temp
        return F.softmax(policy, dim=1), q, d, m


def export(src, dst, log=print, static_batch: int = 0, fp16: bool = False,
           policy_temp: float = 1.0):
    """Convert one .pth checkpoint into a self-contained .onnx graph.

    Split out of main() so the GUI can accept a .pth directly instead of
    making the user run this script by hand first."""
    from model import split_weights, pick_state_dict
    src, which = split_weights(src)
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    raw = pick_state_dict(ckpt, which)
    log(f"Веса: {which}")

    # Use the canonical helper — it recovers ALL architecture knobs including
    # the BT5 trim (qkv_bias / use_rmsnorm / piece_embed_dim). The inline
    # detection this replaced ignored those flags, so a BT5-trained checkpoint
    # silently exported with LayerNorm instead of RMSNorm and no piece_embed —
    # a wrong-architecture ONNX with no error.
    from model import build_net_from_state_dict, describe_arch
    net, sd = build_net_from_state_dict(raw)
    log(f"Архитектура: {describe_arch(net)}")
    result = net.load_state_dict(sd, strict=False)
    if result.missing_keys:
        log(f"⚠️  не заполнено ключей: {len(result.missing_keys)} "
            f"(напр. {result.missing_keys[0]})")
    net.eval()

    wrap = _InferWrap(net, policy_temp=policy_temp).eval()
    if policy_temp != 1.0:
        log(f"Температура политики (встроена в граф): {policy_temp}")
    batch = static_batch if static_batch > 0 else 2
    dummy = torch.zeros(batch, CapablancaNet.INPUT_PLANES,
                        CapablancaNet.BOARD_H, CapablancaNet.BOARD_W)
    common = dict(
        input_names=["board"],
        output_names=["policy", "q", "d", "m"],
        opset_version=18, do_constant_folding=True,
    )
    if static_batch <= 0:
        dyn = {0: "batch"}
        common["dynamic_axes"] = {"board": dyn, "policy": dyn, "q": dyn, "d": dyn, "m": dyn}
    else:
        log(f"Фиксированный batch={static_batch} (для NPU/статических бэкендов)")
    try:
        torch.onnx.export(wrap, dummy, dst, **common)
    except Exception as e:
        log(f"⚠️  dynamo экспорт не справился ({type(e).__name__}). "
            f"Откат на legacy TorchScript exporter…")
        torch.onnx.export(wrap, dummy, dst, dynamo=False, **common)

    # The modern exporter writes weights to a sidecar <name>.data file.
    # Consolidate into a single self-contained .onnx for easy distribution.
    model = onnx.load(dst)                       # resolves external data
    if fp16:
        from onnxconverter_common import float16
        log("Конвертация в FP16 (keep_io_types=True)...")
        model = float16.convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=[
                "Softmax",
                "LayerNormalization",
                "SimplifiedLayerNormalization",
                "Range",
                "TopK",
            ],
        )
        # Ensure blocked terminal ops (e.g. policy Softmax) still emit FP32.
        for out in model.graph.output:
            if out.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16:
                raw_name = f"{out.name}_fp16"
                for node in model.graph.node:
                    for idx, o_name in enumerate(node.output):
                        if o_name == out.name:
                            node.output[idx] = raw_name
                model.graph.node.append(
                    onnx.helper.make_node(
                        "Cast",
                        inputs=[raw_name],
                        outputs=[out.name],
                        to=onnx.TensorProto.FLOAT,
                        name=f"{out.name}_cast_to_fp32",
                    )
                )
                out.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    onnx.save_model(model, dst, save_as_external_data=False)
    sidecar = dst + ".data"
    if os.path.exists(sidecar):
        os.remove(sidecar)
    log(f"✅ Сохранено (один файл): {dst}")
    return dst


def build_arg_parser():
    ap = argparse.ArgumentParser(description="Export CapablancaNet checkpoint to ONNX")
    ap.add_argument("checkpoint", help="Path to .pth (optionally with :ema or :model suffix)")
    ap.add_argument("output", nargs="?", default="capablanca.onnx", help="Output .onnx path")
    ap.add_argument("--static-batch", type=int, default=0,
                    help="Fixed batch size (e.g. 16 for NPU); 0 = dynamic batch")
    ap.add_argument("--fp16", action="store_true",
                    help="Convert ONNX weights to FP16 (~2x smaller; I/O stays FP32)")
    ap.add_argument("--policy-temp", type=float, default=1.0,
                    help="Bake policy temperature into softmax (default: 1.0)")
    return ap


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    export(args.checkpoint, args.output, static_batch=args.static_batch,
           fp16=args.fp16, policy_temp=args.policy_temp)


if __name__ == "__main__":
    main()
