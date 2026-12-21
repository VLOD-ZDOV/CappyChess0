"""INT8 Quantization-Aware Training (QAT) with explicit Q/DQ ONNX export.

Pure PyTorch STE fake-quantization for the CapablancaNet trunk (res_blocks and
transformer_blocks), keeping I/O, ray-scan recurrence, and all output heads in
full precision. QATLinear/QATConv2d subclass nn.Linear/nn.Conv2d so optimizer
routing (Muon/AdamW) and weight/bias state_dict keys stay unchanged.
"""
from __future__ import annotations

import copy
import os
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_QAT_EXCLUDE_PREFIXES: Tuple[str, ...] = (
    "input_conv",
    "ray_blocks",
    "smolgen_shared",
    "value_head",
    "mlh_head",
    "value_error_head",
    "policy_head",
    "opt_policy_head",
    "attack_head",
    "hl_gauss_head",
    "mtp_head",
    "q_head",
    "early_policy_head",
    "early_value_head",
    "future_head",
    "piece_embed",
)


def _ste_quantize_per_tensor(x: torch.Tensor, scale: torch.Tensor, qmax: float = 127.0) -> torch.Tensor:
    xf = x.float()
    s = scale.to(dtype=torch.float32, device=x.device).clamp_min(1e-6)
    q = torch.clamp(torch.round(xf / s), -qmax, qmax)
    xq = q * s
    return (xf + (xq - xf).detach()).to(dtype=x.dtype)


def _ste_quantize_weight_per_channel(w: torch.Tensor, qmax: float = 127.0) -> torch.Tensor:
    wf = w.float()
    reduce_dims = tuple(range(1, wf.ndim))
    amax = wf.detach().abs().amax(dim=reduce_dims, keepdim=True).clamp_min(1e-6)
    scale = amax / qmax
    q = torch.clamp(torch.round(wf / scale), -qmax, qmax)
    wq = q * scale
    return (wf + (wq - wf).detach()).to(dtype=w.dtype)


class FakeQuantAct(nn.Module):
    """Per-tensor symmetric INT8 activation fake-quant with EMA amax observer."""

    def __init__(self, qmax: float = 127.0, momentum: float = 0.05):
        super().__init__()
        self.qmax = float(qmax)
        self.momentum = float(momentum)
        self.observer_enabled = True
        self.fake_quant_enabled = True
        self.register_buffer("amax", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.uint8))

    def _update_observer(self, x: torch.Tensor) -> None:
        with torch.no_grad():
            cur = x.detach().abs().amax().float().clamp_min(1e-5)
            if int(self.initialized.item()) == 0:
                self.amax.copy_(cur)
                self.initialized.fill_(1)
            else:
                self.amax.mul_(1.0 - self.momentum).add_(cur, alpha=self.momentum)

    def scale(self) -> torch.Tensor:
        return self.amax.clamp_min(1e-5) / self.qmax

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.observer_enabled and x.numel() > 0:
            self._update_observer(x)
        if not self.fake_quant_enabled or int(self.initialized.item()) == 0:
            return x
        return _ste_quantize_per_tensor(x, self.scale(), self.qmax)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension."""
    d = x.shape[-1]
    if not _is_power_of_two(d):
        raise ValueError(f"fwht_last_dim requires power-of-2 last dim, got {d}")
    orig_dtype = x.dtype
    y = x.float()
    shape = y.shape
    h = 1
    while h < d:
        y = y.view(*shape[:-1], d // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    y = y.reshape(shape) * (d ** -0.5)
    return y.to(dtype=orig_dtype)


class QATLinear(nn.Linear):
    """Drop-in nn.Linear with symmetric per-tensor act and per-channel weight fake-quant."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
        qmax: float = 127.0,
        momentum: float = 0.05,
    ):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.qmax = float(qmax)
        self.act_quant = FakeQuantAct(qmax=qmax, momentum=momentum)
        if device is not None:
            self.act_quant.to(device=device)

    @classmethod
    def from_float(cls, mod: nn.Linear, qmax: float = 127.0, momentum: float = 0.05) -> "QATLinear":
        qat_mod = cls(
            mod.in_features,
            mod.out_features,
            bias=mod.bias is not None,
            device=mod.weight.device,
            dtype=mod.weight.dtype,
            qmax=qmax,
            momentum=momentum,
        )
        with torch.no_grad():
            qat_mod.weight.copy_(mod.weight)
            if mod.bias is not None:
                qat_mod.bias.copy_(mod.bias)
        return qat_mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = self.act_quant(x)
        wq = (
            _ste_quantize_weight_per_channel(self.weight, self.qmax)
            if self.act_quant.fake_quant_enabled
            else self.weight
        )
        return F.linear(xq, wq, self.bias)


class QATHadamardLinear(QATLinear):
    """QATLinear with orthonormal Hadamard rotation (QuaRot/SpinQuant style).

    Since H is orthogonal (H H^T = I), (x H)(W H)^T == x W^T in full precision,
    while spreading activation/weight outliers uniformly before INT8 rounding.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
        qmax: float = 127.0,
        momentum: float = 0.05,
    ):
        if not _is_power_of_two(in_features):
            raise ValueError(f"QATHadamardLinear requires power-of-2 in_features, got {in_features}")
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            device=device,
            dtype=dtype,
            qmax=qmax,
            momentum=momentum,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xh = fwht_last_dim(x)
        xq = self.act_quant(xh)
        if self.act_quant.fake_quant_enabled:
            wh = fwht_last_dim(self.weight)
            wq = _ste_quantize_weight_per_channel(wh, self.qmax)
            return F.linear(xq, wq, self.bias)
        wh = fwht_last_dim(self.weight)
        return F.linear(xq, wh, self.bias)


class QATConv2d(nn.Conv2d):
    """Drop-in nn.Conv2d with symmetric per-tensor act and per-channel weight fake-quant."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        device=None,
        dtype=None,
        qmax: float = 127.0,
        momentum: float = 0.05,
    ):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )
        self.qmax = float(qmax)
        self.act_quant = FakeQuantAct(qmax=qmax, momentum=momentum)
        if device is not None:
            self.act_quant.to(device=device)

    @classmethod
    def from_float(cls, mod: nn.Conv2d, qmax: float = 127.0, momentum: float = 0.05) -> "QATConv2d":
        qat_mod = cls(
            mod.in_channels,
            mod.out_channels,
            mod.kernel_size,
            stride=mod.stride,
            padding=mod.padding,
            dilation=mod.dilation,
            groups=mod.groups,
            bias=mod.bias is not None,
            padding_mode=mod.padding_mode,
            device=mod.weight.device,
            dtype=mod.weight.dtype,
            qmax=qmax,
            momentum=momentum,
        )
        with torch.no_grad():
            qat_mod.weight.copy_(mod.weight)
            if mod.bias is not None:
                qat_mod.bias.copy_(mod.bias)
        return qat_mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = self.act_quant(x)
        wq = (
            _ste_quantize_weight_per_channel(self.weight, self.qmax)
            if self.act_quant.fake_quant_enabled
            else self.weight
        )
        return self._conv_forward(xq, wq, self.bias)


def _is_excluded(full_name: str, exclude_prefixes: Tuple[str, ...]) -> bool:
    for prefix in exclude_prefixes:
        if full_name == prefix or full_name.startswith(prefix + "."):
            return True
    return False


def prepare_qat(
    model: nn.Module,
    exclude_prefixes: Tuple[str, ...] = DEFAULT_QAT_EXCLUDE_PREFIXES,
    qmax: float = 127.0,
    momentum: float = 0.05,
    use_hadamard: bool = False,
) -> int:
    """Wrap eligible trunk nn.Linear and nn.Conv2d modules in place for INT8 QAT."""
    wrapped = 0
    excluded_ids = {
        id(mod)
        for name, mod in model.named_modules()
        if name and _is_excluded(name, exclude_prefixes)
    }
    replaced: dict[int, nn.Module] = {}

    def _recurse(parent: nn.Module, prefix: str) -> None:
        nonlocal wrapped
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if _is_excluded(full_name, exclude_prefixes) or id(child) in excluded_ids:
                continue
            if id(child) in replaced:
                setattr(parent, name, replaced[id(child)])
                continue
            if isinstance(child, (QATLinear, QATConv2d)):
                continue
            if isinstance(child, nn.Linear):
                if use_hadamard and child.in_features >= 256 and _is_power_of_two(child.in_features):
                    qmod = QATHadamardLinear.from_float(child, qmax=qmax, momentum=momentum)
                else:
                    qmod = QATLinear.from_float(child, qmax=qmax, momentum=momentum)
                replaced[id(child)] = qmod
                setattr(parent, name, qmod)
                wrapped += 1
            elif isinstance(child, nn.Conv2d):
                qmod = QATConv2d.from_float(child, qmax=qmax, momentum=momentum)
                replaced[id(child)] = qmod
                setattr(parent, name, qmod)
                wrapped += 1
            else:
                _recurse(child, full_name)

    _recurse(model, "")
    return wrapped


def set_qat_observer(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, FakeQuantAct):
            m.observer_enabled = bool(enabled)


def set_qat_enabled(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, FakeQuantAct):
            m.fake_quant_enabled = bool(enabled)


@torch.no_grad()
def calibrate_qat(model: nn.Module, batches: Iterable[torch.Tensor]) -> int:
    """Calibrate activation amax observers, then freeze observers and enable fake-quant."""
    was_training = model.training
    model.eval()
    for m in model.modules():
        if isinstance(m, FakeQuantAct):
            m.train(True)
            m.observer_enabled = True
            m.fake_quant_enabled = False
    n = 0
    for batch in batches:
        model(batch)
        n += 1
    for m in model.modules():
        if isinstance(m, FakeQuantAct):
            m.observer_enabled = False
            m.fake_quant_enabled = True
    model.train(was_training)
    return n


def strip_qat_state_dict(state_dict: dict) -> dict:
    """Remove FakeQuantAct buffers so a QAT checkpoint loads into a plain CapablancaNet."""
    return {k: v for k, v in state_dict.items() if ".act_quant." not in k}


def _compute_weight_scale(w: torch.Tensor, qmax: float = 127.0) -> torch.Tensor:
    reduce_dims = tuple(range(1, w.ndim))
    return w.detach().float().abs().amax(dim=reduce_dims).clamp_min(1e-6) / qmax


def _qdq_per_tensor_onnx(x: torch.Tensor, scale: torch.Tensor, zp: torch.Tensor) -> torch.Tensor:
    q = torch.ops.quantized_decomposed.quantize_per_tensor(x, scale, zp, -127, 127, torch.int8)
    return torch.ops.quantized_decomposed.dequantize_per_tensor(q, scale, zp, -127, 127, torch.int8)


def _qdq_per_channel_onnx(w: torch.Tensor, scale: torch.Tensor, zp: torch.Tensor) -> torch.Tensor:
    q = torch.ops.quantized_decomposed.quantize_per_channel(w, scale, zp, 0, -127, 127, torch.int8)
    return torch.ops.quantized_decomposed.dequantize_per_channel(q, scale, zp, 0, -127, 127, torch.int8)


def _onnx_insert_qdq_nodes(model_proto, qat_specs: dict) -> int:
    """Insert explicit ONNX QuantizeLinear/DequantizeLinear nodes on quantized trunk ops."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    graph = model_proto.graph
    init_map = {t.name: t for t in graph.initializer}
    inserted = 0

    def _add_init(name: str, arr: np.ndarray):
        if name in init_map:
            return name
        t = numpy_helper.from_array(arr, name=name)
        graph.initializer.append(t)
        init_map[name] = t
        return name

    # Build lookup from normalized weight name -> (act_scale, w_scale_np)
    # Match against ONNX initializer names (PyTorch exporter preserves module parameter names).
    matched_inits = {}
    for init_name in list(init_map.keys()):
        for mod_name, spec in qat_specs.items():
            w_key = f"{mod_name}.weight"
            if init_name == w_key or init_name.endswith("." + w_key):
                matched_inits[init_name] = (mod_name, spec)
                break

    new_nodes = []
    for node in graph.node:
        hit = None
        if node.op_type in ("Gemm", "MatMul", "Conv") and len(node.input) >= 2:
            w_name = node.input[1]
            if w_name in matched_inits:
                hit = (1, w_name, matched_inits[w_name])
            elif node.input[0] in matched_inits:
                hit = (0, node.input[0], matched_inits[node.input[0]])

        if hit is None:
            new_nodes.append(node)
            continue

        w_idx, w_name, (mod_name, (act_scale, w_scale)) = hit
        a_idx = 0 if w_idx == 1 else 1
        a_name = node.input[a_idx]
        tag = f"qat_{inserted}_{mod_name.replace('.', '_')}"

        # Activation per-tensor Q/DQ (symmetric INT8: zero_point = 0)
        a_s_name = _add_init(f"{tag}_a_scale", np.array(act_scale, dtype=np.float32))
        a_z_name = _add_init(f"{tag}_a_zp", np.array(0, dtype=np.int8))
        a_q = f"{tag}_a_q"
        a_dq = f"{tag}_a_dq"
        new_nodes.append(helper.make_node("QuantizeLinear", [a_name, a_s_name, a_z_name], [a_q], name=f"{tag}_QuantAct"))
        new_nodes.append(helper.make_node("DequantizeLinear", [a_q, a_s_name, a_z_name], [a_dq], name=f"{tag}_DequantAct"))

        # Weight per-channel Q/DQ (symmetric INT8, axis=0 for Conv/Gemm, axis=1 for transposed MatMul)
        w_arr = numpy_helper.to_array(init_map[w_name])
        axis = 0
        if node.op_type == "MatMul":
            # Linear weights in PyTorch dynamo MatMul are transposed to (in, out).
            if w_arr.ndim == 2 and w_arr.shape[1] == len(w_scale) and w_arr.shape[0] != len(w_scale):
                axis = 1
            elif w_arr.ndim == 2 and w_arr.shape[1] == len(w_scale) and w_arr.shape[0] == len(w_scale):
                axis = 1
        if w_arr.ndim == 2 and w_scale.shape[0] != w_arr.shape[axis]:
            # Fallback to per-tensor scale if exporter folded/reshaped weight unexpectedly.
            w_s_arr = np.array(float(w_scale.max()), dtype=np.float32)
            w_z_arr = np.array(0, dtype=np.int8)
            q_attrs = {}
        else:
            w_s_arr = w_scale.astype(np.float32)
            w_z_arr = np.zeros_like(w_s_arr, dtype=np.int8)
            q_attrs = {"axis": axis}

        w_s_name = _add_init(f"{tag}_w_scale", w_s_arr)
        w_z_name = _add_init(f"{tag}_w_zp", w_z_arr)
        w_q = f"{tag}_w_q"
        w_dq = f"{tag}_w_dq"
        new_nodes.append(helper.make_node("QuantizeLinear", [w_name, w_s_name, w_z_name], [w_q], name=f"{tag}_QuantW", **q_attrs))
        new_nodes.append(helper.make_node("DequantizeLinear", [w_q, w_s_name, w_z_name], [w_dq], name=f"{tag}_DequantW", **q_attrs))

        node.input[a_idx] = a_dq
        node.input[w_idx] = w_dq
        new_nodes.append(node)
        inserted += 1

    del graph.node[:]
    graph.node.extend(new_nodes)
    # Ensure opset >= 13 for per-channel Q/DQ axis attribute.
    has_default = False
    for imp in model_proto.opset_import:
        if imp.domain == "" or imp.domain == "ai.onnx":
            imp.version = max(imp.version, 13)
            has_default = True
    if not has_default:
        model_proto.opset_import.append(helper.make_opsetid("", 18))
    return inserted


def export_qat_onnx(
    model: nn.Module,
    dst: str,
    static_batch: int = 0,
    opset_version: int = 18,
    log=print,
) -> str:
    """Export a QAT-prepared CapablancaNet to ONNX with explicit INT8 Q/DQ nodes.

    Exports a clean FP32 graph from CPU (stripping fake-quant STE ops) and then
    inserts explicit symmetric INT8 QuantizeLinear/DequantizeLinear nodes on
    every calibrated QATLinear/QATConv2d layer using its stored amax scale.
    """
    import onnx

    src = model._orig_mod if hasattr(model, "_orig_mod") else model
    qat_specs = {}
    for name, mod in src.named_modules():
        if isinstance(mod, (QATLinear, QATConv2d)):
            if int(mod.act_quant.initialized.item()) == 0:
                a_scale = 1.0 / mod.qmax
            else:
                a_scale = float(mod.act_quant.scale().detach().cpu().item())
            w_scale = _compute_weight_scale(mod.weight, mod.qmax).cpu().numpy()
            qat_specs[name] = (a_scale, w_scale)

    if not qat_specs:
        raise ValueError("No QATLinear/QATConv2d layers found; call prepare_qat() first.")

    # Build a clean float copy without fake-quant ops for reliable ONNX lowering.
    plain = copy.deepcopy(src).float().cpu().eval()
    for name, mod in list(plain.named_modules()):
        if isinstance(mod, (QATLinear, QATConv2d)):
            parts = name.split(".")
            parent = plain
            for p in parts[:-1]:
                parent = getattr(parent, p)
            if isinstance(mod, QATLinear):
                new_m = nn.Linear(mod.in_features, mod.out_features, bias=mod.bias is not None)
                with torch.no_grad():
                    new_m.weight.copy_(mod.weight)
                    if mod.bias is not None:
                        new_m.bias.copy_(mod.bias)
            else:
                new_m = nn.Conv2d(
                    mod.in_channels, mod.out_channels, mod.kernel_size,
                    stride=mod.stride, padding=mod.padding, dilation=mod.dilation,
                    groups=mod.groups, bias=mod.bias is not None, padding_mode=mod.padding_mode,
                )
                with torch.no_grad():
                    new_m.weight.copy_(mod.weight)
                    if mod.bias is not None:
                        new_m.bias.copy_(mod.bias)
            setattr(parent, parts[-1], new_m)

    class _RawInfer(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.net = inner

        def forward(self, x):
            out = self.net(x)
            if isinstance(out, tuple) and len(out) >= 3 and out[2] is not None:
                return out[0], out[1], out[2]
            return out[0], out[1]

    wrap = _RawInfer(plain).eval()
    batch = static_batch if static_batch > 0 else 2
    dummy = torch.zeros(batch, plain.INPUT_PLANES, plain.BOARD_H, plain.BOARD_W, dtype=torch.float32)
    out_names = ["policy", "wdl", "mlh"] if getattr(plain, "enable_mlh", True) else ["policy", "wdl"]
    common = dict(
        input_names=["board"],
        output_names=out_names,
        opset_version=opset_version,
        do_constant_folding=True,
    )
    if static_batch <= 0:
        dyn = {0: "batch"}
        common["dynamic_axes"] = {"board": dyn, **{k: dyn for k in out_names}}

    try:
        torch.onnx.export(wrap, (dummy,), dst, dynamo=True, **common)
    except Exception:
        torch.onnx.export(wrap, (dummy,), dst, dynamo=False, **common)

    proto = onnx.load(dst)
    # Remove any external data sidecar after loading into memory.
    inserted = _onnx_insert_qdq_nodes(proto, qat_specs)
    onnx.save_model(proto, dst, save_as_external_data=False)
    sidecar = dst + ".data"
    if os.path.exists(sidecar):
        os.remove(sidecar)
    onnx.checker.check_model(proto)
    log(f"QAT ONNX saved: {dst} ({inserted}/{len(qat_specs)} layers wrapped with INT8 Q/DQ)")
    return dst
