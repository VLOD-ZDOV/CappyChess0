"""Self-play inference through TensorRT.

Why: measured 14.09 on this network (47M, 384 channels) it gave 1.40x on batch 96 and 1.50x
on 256 against the current path (BF16 weight copy + torch.compile), with the best move agreeing in
100% of positions and an evaluation discrepancy of 0.0008. TensorRT
builds the graph ahead of time, trying implementations of each layer on this specific
GPU, and fuses small operations — and we are bound exactly by their number.

The engine is rebuilt every iteration: the weights change after training, and
UltraFastMCTS is created anew in generate_games, so no separate lifetime
management is needed.

Precision: the graph runs in FP16. FP8 and FP4 were checked and rejected — 1.19x at an evaluation
error of 0.035 (forty times worse than FP16), see project_vram_384ch and the analysis in HANDOVER."""
import os
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn


class _RawOutputs(nn.Module):
    """Only what the search consumes: policy logits, WDL and moves-left.

    The future head is training-only and not needed in search; extra outputs stop TensorRT
    from fusing the graph."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        out = self.net(x)
        if isinstance(out, tuple) and len(out) >= 3:
            return out[0], out[1], out[2]
        if isinstance(out, tuple) and len(out) == 2:
            return out[0], out[1]
        return out


class TRTNet:
    """A wrapper around the TensorRT engine, indistinguishable for the search from a normal network:
    takes (B, C, H, W) and returns a tuple of logits."""

    def __init__(self, net: nn.Module, device, max_batch: int,
                 workspace_gb: float = 2.0, refit: bool = False,
                 int8_qat: bool = False, log=print):
        import tensorrt as trt                      # import here: not needed when TRT is off
        self._trt = trt
        self._logger = trt.Logger(trt.Logger.WARNING)
        self.device = device
        self.max_batch = int(max_batch)
        self.refit_enabled = bool(refit)
        self.int8_qat = bool(int8_qat)

        src = net._orig_mod if hasattr(net, "_orig_mod") else net
        # The export runs from the CPU: on the GPU RMSNorm is executed by the fused
        # aten._fused_rms_norm kernel, which has no ONNX representation and
        # the export fails. On the CPU it decomposes into primitives.
        import copy as _copy
        t0 = time.time()
        if self.int8_qat:
            import qat as qat_mod
            fd, onnx_path = tempfile.mkstemp(suffix=".onnx")
            os.close(fd)
            qat_mod.export_qat_onnx(src, onnx_path, log=log)
        else:
            wrapper = _RawOutputs(_copy.deepcopy(src).float().cpu()).eval()
            onnx_path = self._export(wrapper)
        t_export = time.time() - t0

        t0 = time.time()
        self._engine = self._build(onnx_path, workspace_gb)
        t_build = time.time() - t0
        os.unlink(onnx_path)

        self._ctx = self._engine.create_execution_context()
        self._in_name = self._engine.get_tensor_name(0)
        self._out_names = [self._engine.get_tensor_name(i)
                           for i in range(self._engine.num_io_tensors)
                           if self._engine.get_tensor_mode(
                               self._engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT]
        self._dtypes = {trt.float32: torch.float32, trt.float16: torch.float16}
        self.in_dtype = self._dtypes[self._engine.get_tensor_dtype(self._in_name)]
        self._stream = torch.cuda.Stream()
        self._bufs = {}
        mode_tag = "INT8-QAT" if self.int8_qat else "FP16"
        refit_tag = "+REFIT" if self.refit_enabled else ""
        log(f"   TensorRT ({mode_tag}{refit_tag}): движок собран (экспорт {t_export:.0f} с, "
            f"сборка {t_build:.0f} с, батч до {self.max_batch})")

    def _export(self, wrapper):
        """FP32 graph by torch means, then converted to FP16.

        A direct half-precision export from torch on this model fails
        ("Translate the graph into ONNX ❌"), while converting a ready graph works."""
        import onnx
        from onnxconverter_common import float16
        from model import CapablancaNet

        fd, path = tempfile.mkstemp(suffix=".onnx")
        os.close(fd)
        dummy = torch.zeros(2, CapablancaNet.INPUT_PLANES, CapablancaNet.BOARD_H,
                            CapablancaNet.BOARD_W)
        with torch.no_grad():
            torch.onnx.export(wrapper, (dummy,), path, input_names=["board"],
                              output_names=["policy", "wdl", "mlh"],
                              opset_version=18, dynamic_axes={"board": {0: "batch"}},
                              dynamo=True)
        m16 = float16.convert_float_to_float16(onnx.load(path), keep_io_types=False,
                                               disable_shape_infer=True)
        onnx.save(m16, path)
        return path

    def _build(self, onnx_path, workspace_gb):
        trt = self._trt
        b = trt.Builder(self._logger)
        net = b.create_network(0)
        parser = trt.OnnxParser(net, self._logger)
        if not parser.parse(open(onnx_path, "rb").read()):
            errs = "; ".join(str(parser.get_error(i)) for i in range(min(parser.num_errors, 3)))
            raise RuntimeError(f"TensorRT не разобрал граф: {errs}")
        cfg = b.create_builder_config()
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
        if self.refit_enabled:
            cfg.set_flag(trt.BuilderFlag.REFIT)
        if self.int8_qat:
            if hasattr(trt.BuilderFlag, "INT8"):
                cfg.set_flag(trt.BuilderFlag.INT8)
            if hasattr(trt.BuilderFlag, "FP16"):
                cfg.set_flag(trt.BuilderFlag.FP16)
        inp = net.get_input(0)
        c, h, w = inp.shape[1], inp.shape[2], inp.shape[3]
        prof = b.create_optimization_profile()
        # The search feeds batches of different lengths (adaptive buckets plus padding
        # the last batch), hence a profile from one to the ceiling.
        prof.set_shape(inp.name, (1, c, h, w), (self.max_batch, c, h, w),
                       (self.max_batch, c, h, w))
        cfg.add_optimization_profile(prof)
        plan = b.build_serialized_network(net, cfg)
        if plan is None:
            raise RuntimeError("TensorRT не собрал движок")
        return trt.Runtime(self._logger).deserialize_cuda_engine(bytes(plan))

    def _out_buf(self, name, shape):
        key = (name, shape)
        buf = self._bufs.get(key)
        if buf is None:
            buf = torch.empty(shape, dtype=self._dtypes[self._engine.get_tensor_dtype(name)],
                              device=self.device)
            self._bufs[key] = buf
        return buf

    def __call__(self, x: torch.Tensor):
        if x.shape[0] > self.max_batch:
            raise RuntimeError(f"батч {x.shape[0]} больше потолка движка {self.max_batch}")
        x = x.to(self.in_dtype).contiguous()
        self._ctx.set_input_shape(self._in_name, tuple(x.shape))
        self._ctx.set_tensor_address(self._in_name, x.data_ptr())
        outs = []
        for name in self._out_names:
            buf = self._out_buf(name, tuple(self._ctx.get_tensor_shape(name)))
            self._ctx.set_tensor_address(name, buf.data_ptr())
            outs.append(buf)
        self._ctx.execute_async_v3(self._stream.cuda_stream)
        torch.cuda.current_stream().wait_stream(self._stream)
        return tuple(outs)

    def refit_from_net(self, net: nn.Module) -> float:
        """Update TensorRT engine weights in place via official OnnxParserRefitter."""
        if not self.refit_enabled:
            raise RuntimeError("TRTNet was built without refit=True")
        trt = self._trt
        src = net._orig_mod if hasattr(net, "_orig_mod") else net
        import copy as _copy
        t0 = time.perf_counter()
        wrapper = _RawOutputs(_copy.deepcopy(src).float().cpu()).eval()
        onnx_path = self._export(wrapper)
        try:
            refitter = trt.Refitter(self._engine, self._logger)
            parser_refitter = trt.OnnxParserRefitter(refitter, self._logger)
            if not parser_refitter.refit_from_file(onnx_path):
                errs = "; ".join(
                    str(parser_refitter.get_error(i))
                    for i in range(min(parser_refitter.num_errors, 3))
                )
                raise RuntimeError(f"OnnxParserRefitter failed: {errs}")
            if not refitter.refit_cuda_engine():
                raise RuntimeError("TensorRT refit_cuda_engine() failed")
        finally:
            if os.path.exists(onnx_path):
                os.unlink(onnx_path)
        return time.perf_counter() - t0

    def eval(self):
        return self

    def train(self, mode=True):
        return self
