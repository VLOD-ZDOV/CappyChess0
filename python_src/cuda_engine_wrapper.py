"""ctypes wrapper for the native C++/CUDA inference library (libcapablanca_cuda.so).

Includes a CLI parity + throughput benchmark (--ckpt, --weights, --batches)
to run once the GPU is idle.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from typing import Optional, Tuple

import numpy as np


class CudaEngine:
    def __init__(
        self,
        weights_path: str,
        max_batch: int = 256,
        use_cuda_graphs: bool = True,
        lib_path: Optional[str] = None,
    ):
        if lib_path is None:
            lib_path = os.environ.get("CB_CUDA_LIB", "/tmp/cuda-engine-build/libcapablanca_cuda.so")
        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"libcapablanca_cuda.so not found at {lib_path}")
        self._lib = ctypes.CDLL(lib_path)
        self._lib.cb_cuda_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        self._lib.cb_cuda_create.restype = ctypes.c_void_p
        self._lib.cb_cuda_destroy.argtypes = [ctypes.c_void_p]
        self._lib.cb_cuda_destroy.restype = None
        self._lib.cb_cuda_last_error.argtypes = [ctypes.c_void_p]
        self._lib.cb_cuda_last_error.restype = ctypes.c_char_p
        self._lib.cb_cuda_reload_weights.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.cb_cuda_reload_weights.restype = ctypes.c_int
        self._lib.cb_cuda_infer_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._lib.cb_cuda_infer_f32.restype = ctypes.c_int
        self._lib.cb_cuda_infer_device_f16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._lib.cb_cuda_infer_device_f16.restype = ctypes.c_int
        self._lib.cb_cuda_infer_device_f16_q.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._lib.cb_cuda_infer_device_f16_q.restype = ctypes.c_int

        self.max_batch = int(max_batch)
        self._handle = self._lib.cb_cuda_create(
            weights_path.encode("utf-8"), self.max_batch, 1 if use_cuda_graphs else 0
        )
        if not self._handle:
            raise RuntimeError("cb_cuda_create returned NULL")
        err = self.last_error()
        if err:
            self.close()
            raise RuntimeError(f"cb_cuda_create failed: {err}")

    def reload_weights(self, weights_path: str) -> None:
        if not self._handle:
            raise RuntimeError("CudaEngine is closed")
        rc = self._lib.cb_cuda_reload_weights(self._handle, weights_path.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"cb_cuda_reload_weights failed (rc={rc}): {self.last_error()}")

    def last_error(self) -> str:
        if not self._handle:
            return ""
        raw = self._lib.cb_cuda_last_error(self._handle)
        return raw.decode("utf-8", errors="ignore") if raw else ""

    def infer(
        self, boards_nchw: np.ndarray, want_value_err: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        arr = np.ascontiguousarray(boards_nchw, dtype=np.float32)
        b = arr.shape[0]
        pol = np.empty((b, 7000), dtype=np.float32)
        wdl = np.empty((b, 3), dtype=np.float32)
        mlh = np.empty((b,), dtype=np.float32)
        verr = np.empty((b,), dtype=np.float32) if want_value_err else None
        rc = self._lib.cb_cuda_infer_f32(
            self._handle,
            b,
            arr.ctypes.data_as(ctypes.c_void_p),
            pol.ctypes.data_as(ctypes.c_void_p),
            wdl.ctypes.data_as(ctypes.c_void_p),
            mlh.ctypes.data_as(ctypes.c_void_p),
            verr.ctypes.data_as(ctypes.c_void_p) if verr is not None else None,
        )
        if rc != 0:
            raise RuntimeError(f"cb_cuda_infer_f32 failed (rc={rc}): {self.last_error()}")
        return pol, wdl, mlh, verr

    def infer_torch(self, boards_cuda_f16, stream=None, want_q_move: bool = False):
        """Zero-copy GPU tensor inference (input: CUDA FP16 NCHW (B, 139, 8, 10))."""
        import torch

        b = int(boards_cuda_f16.shape[0])
        x = boards_cuda_f16.contiguous()
        pol = torch.empty((b, 7000), dtype=torch.float32, device=x.device)
        wdl = torch.empty((b, 3), dtype=torch.float32, device=x.device)
        mlh = torch.empty((b,), dtype=torch.float32, device=x.device)
        verr = torch.empty((b,), dtype=torch.float32, device=x.device)
        s_ptr = ctypes.c_void_p(int(stream.cuda_stream)) if stream is not None else None
        if want_q_move:
            qm = torch.empty((b, 7000), dtype=torch.float32, device=x.device)
            rc = self._lib.cb_cuda_infer_device_f16_q(
                self._handle,
                b,
                ctypes.c_void_p(x.data_ptr()),
                ctypes.c_void_p(pol.data_ptr()),
                ctypes.c_void_p(wdl.data_ptr()),
                ctypes.c_void_p(mlh.data_ptr()),
                ctypes.c_void_p(verr.data_ptr()),
                ctypes.c_void_p(qm.data_ptr()),
                s_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"cb_cuda_infer_device_f16_q failed (rc={rc}): {self.last_error()}")
            return pol, wdl, mlh, verr, qm
        rc = self._lib.cb_cuda_infer_device_f16(
            self._handle,
            b,
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(pol.data_ptr()),
            ctypes.c_void_p(wdl.data_ptr()),
            ctypes.c_void_p(mlh.data_ptr()),
            ctypes.c_void_p(verr.data_ptr()),
            s_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"cb_cuda_infer_device_f16 failed (rc={rc}): {self.last_error()}")
        return pol, wdl, mlh, verr

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.cb_cuda_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()


class CudaEngineNet:
    """PyTorch-like wrapper around native CudaEngine with in-place weight reload."""

    def __init__(
        self,
        net,
        device,
        max_batch: int = 256,
        lib_path: Optional[str] = None,
        use_cuda_graphs: bool = True,
    ):
        self.device = device
        self.max_batch = int(max_batch)
        self.refit_enabled = True
        self._tmp_path = f"/tmp/cb_cuda_{os.getpid()}_{id(self)}.cbw1"
        self._eng = None
        self._export_to_tmp(net)
        try:
            self._eng = CudaEngine(
                self._tmp_path,
                max_batch=self.max_batch,
                use_cuda_graphs=use_cuda_graphs,
                lib_path=lib_path,
            )
        finally:
            self._rm_tmp()

    def _export_to_tmp(self, net) -> None:
        from export_cuda_weights import export_cbw1_from_net

        src = net._orig_mod if hasattr(net, "_orig_mod") else net
        export_cbw1_from_net(src, self._tmp_path, log=None)

    def _rm_tmp(self) -> None:
        try:
            if os.path.exists(self._tmp_path):
                os.unlink(self._tmp_path)
        except OSError:
            pass

    def eval(self):
        return self

    def refit_from_net(self, net) -> None:
        import torch

        if self._eng is None:
            raise RuntimeError("CudaEngineNet is closed")
        self._export_to_tmp(net)
        try:
            torch.cuda.synchronize()
            self._eng.reload_weights(self._tmp_path)
        finally:
            self._rm_tmp()

    def __call__(self, x, return_value_err: bool = False, return_q_move: bool = False, **kwargs):
        return self.forward(
            x, return_value_err=return_value_err, return_q_move=return_q_move, **kwargs
        )

    def forward(self, x, return_value_err: bool = False, return_q_move: bool = False, **kwargs):
        import torch

        if self._eng is None:
            raise RuntimeError("CudaEngineNet is closed")
        if x.dtype != torch.float16:
            x = x.half()
        x = x.contiguous()
        stream = torch.cuda.current_stream(x.device)
        b = int(x.shape[0])
        if b <= self.max_batch:
            if return_q_move:
                pol, wdl, mlh, verr, qm = self._eng.infer_torch(x, stream=stream, want_q_move=True)
            else:
                pol, wdl, mlh, verr = self._eng.infer_torch(x, stream=stream, want_q_move=False)
                qm = None
        else:
            pols, wdls, mlhs, verrs, qms = [], [], [], [], []
            for start in range(0, b, self.max_batch):
                res = self._eng.infer_torch(
                    x[start:start + self.max_batch], stream=stream, want_q_move=return_q_move
                )
                pols.append(res[0])
                wdls.append(res[1])
                mlhs.append(res[2])
                verrs.append(res[3])
                if return_q_move:
                    qms.append(res[4])
            pol = torch.cat(pols, dim=0)
            wdl = torch.cat(wdls, dim=0)
            mlh = torch.cat(mlhs, dim=0)
            verr = torch.cat(verrs, dim=0)
            qm = torch.cat(qms, dim=0) if return_q_move else None
        if return_q_move:
            return pol, wdl, mlh, None, {"q_move": qm, "value_err": verr if return_value_err else None}
        if return_value_err:
            return pol, wdl, mlh, None, verr
        return pol, wdl, mlh, None

    def close(self) -> None:
        if getattr(self, "_eng", None) is not None:
            self._eng.close()
            self._eng = None
        self._rm_tmp()

    def __del__(self):
        self.close()


def _bench_cli():
    ap = argparse.ArgumentParser(description="Benchmark & parity check for native cuda_engine")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", default="/tmp/cuda-engine-build/model_9_0.cbw1")
    ap.add_argument("--lib", default="/tmp/cuda-engine-build/libcapablanca_cuda.so")
    ap.add_argument("--batches", default="1,8,16,32,64,128,256")
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()

    import copy
    import torch
    import torch.nn.functional as F

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, os.path.join(root, "python_src"))
    from model import build_net_from_state_dict, pick_state_dict

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net, sd = build_net_from_state_dict(pick_state_dict(ckpt, "ema"))
    net.load_state_dict(sd, strict=False)
    net = net.eval().cuda()
    c_net = torch.compile(copy.deepcopy(net).bfloat16().eval(), mode="default", dynamic=False)

    batches = [int(x) for x in args.batches.split(",")]
    eng = CudaEngine(args.weights, max_batch=max(batches), use_cuda_graphs=True, lib_path=args.lib)

    print(
        f"{'B':>3s} | {'PT ms / l/s':>18s} | {'CUDA H2H ms / l/s':>24s} | "
        f"{'CUDA D2D ms / l/s':>18s} | {'top1':>6s} | {'q_mae':>7s} | {'mlh_mae':>7s} | {'p_max':>6s} | {'w_max':>6s}"
    )
    print("-" * 118)
    for b in batches:
        np.random.seed(42 + b)
        x_np = (np.random.randn(b, 139, 8, 10).astype(np.float32) * 0.2)
        x_t = torch.from_numpy(x_np).cuda()
        x_bf16 = x_t.bfloat16()
        x_f16 = x_t.half()

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_ref, w_ref, m_ref, _ = net(x_t)
        p_ref_np = p_ref.float().cpu().numpy()
        w_ref_t = F.softmax(w_ref.float(), dim=1)
        q_ref_np = (w_ref_t[:, 0] - w_ref_t[:, 2]).cpu().numpy()
        m_ref_np = torch.sigmoid(m_ref.float()).view(-1).cpu().numpy()

        # PyTorch torch.compile BF16 benchmark
        with torch.no_grad():
            for _ in range(5):
                c_net(x_bf16)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.iters):
                c_net(x_bf16)
            torch.cuda.synchronize()
            pt_dt = time.perf_counter() - t0
        pt_ms = 1000.0 * pt_dt / args.iters
        pt_lps = (b * args.iters) / pt_dt

        # CUDA engine H2H (includes H2D + CUDA Graph + D2H)
        pol, wdl, mlh, _ = eng.infer(x_np)
        p_diff = float(np.abs(pol - p_ref_np).max())
        w_diff = float(np.abs(wdl - w_ref.float().cpu().numpy()).max())
        top1_agree = float((pol.argmax(axis=1) == p_ref_np.argmax(axis=1)).mean())
        w_cuda_t = torch.from_numpy(wdl)
        w_cuda_p = F.softmax(w_cuda_t, dim=1)
        q_cuda_np = (w_cuda_p[:, 0] - w_cuda_p[:, 2]).numpy()
        q_mae = float(np.abs(q_cuda_np - q_ref_np).mean())
        m_cuda_np = torch.sigmoid(torch.from_numpy(mlh)).numpy()
        mlh_mae = float(np.abs(m_cuda_np - m_ref_np).mean())

        for _ in range(5):
            eng.infer(x_np)
        t0 = time.perf_counter()
        for _ in range(args.iters):
            eng.infer(x_np)
        h2h_dt = time.perf_counter() - t0
        h2h_ms = 1000.0 * h2h_dt / args.iters
        h2h_lps = (b * args.iters) / h2h_dt
        speedup = h2h_lps / max(pt_lps, 1e-6)

        # CUDA engine D2D zero-copy (no host copy, note: no CUDA Graph in device_f16 path)
        for _ in range(5):
            eng.infer_torch(x_f16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            eng.infer_torch(x_f16)
        torch.cuda.synchronize()
        d2d_dt = time.perf_counter() - t0
        d2d_ms = 1000.0 * d2d_dt / args.iters
        d2d_lps = (b * args.iters) / d2d_dt

        print(
            f"{b:3d} | {pt_ms:6.3f} / {pt_lps:9.1f} | "
            f"{h2h_ms:6.3f} / {h2h_lps:8.1f} ({speedup:4.2f}x) | "
            f"{d2d_ms:6.3f} / {d2d_lps:9.1f} | "
            f"{top1_agree:6.3f} | {q_mae:7.5f} | {mlh_mae:7.5f} | {p_diff:6.3f} | {w_diff:6.3f}"
        )


if __name__ == "__main__":
    _bench_cli()
