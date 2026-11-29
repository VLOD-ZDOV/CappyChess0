"""Does the network memorise the buffer or generalise.

Positions in the buffer are stored in order of appearance: the old ones have been through many gradient
steps, the fresh ones almost none. The same network on both.
A large gap = memorisation; then `value_loss` in the training log measures
memory, not strength, and cannot be trusted.

Measured 2026-09-09 on run v6 (which lost 198 Elo in 30 iterations):
    old 0.163 / fresh 0.891 — a 5.5x gap
    configA, which had seen none of the positions: 0.708 / 0.836 — no gap

Two bugs of the first version, found 2026-09-10 — the conclusions about v7 are invalid
because of them:
  * The buffer is a ring. When it is full, a new position is written over the oldest
    one at the pointer, and physical row 0 is no longer the oldest. The first
    version took the first and last rows of the file, i.e. on a full buffer it compared two
    arbitrary pieces. The order by age is now restored from meta = [ptr, full]: the oldest row is ptr.
  * The weights were taken as `ema or model`, while eval.py measures the live ones. On v7 the shadow
    was almost the same as the initial network, and "a 1.0x gap" was guaranteed.
    Now the default is live weights, the shadow is selected with the `path.pth:ema` suffix."""
import argparse, sys
import numpy as np, torch, torch.nn.functional as F
import os, shutil, tempfile
import buffer_io
from model import build_net_from_state_dict, CapablancaNet, split_weights, pick_state_dict
from train import unpack_policy, value_draw_to_wdl


def slice_rows(d, rows):
    b = d["boards"][rows].astype(np.float32).reshape(
        -1, CapablancaNet.INPUT_PLANES, CapablancaNet.BOARD_H, CapablancaNet.BOARD_W)
    pol = np.stack([unpack_policy((d["pol_idx"][r], d["pol_val"][r])) for r in rows])
    wdl = np.stack([value_draw_to_wdl(float(d["values"][r]), float(d["draws"][r]))
                    for r in rows])
    return torch.from_numpy(b), torch.from_numpy(pol), torch.from_numpy(wdl)


def age_order(d):
    """Row indices of the buffer from oldest to freshest.

    push() writes into data[ptr] and advances ptr; while the buffer is not full this is
    the usual append to the end. After it fills, data[ptr] is the oldest
    position (the next to be overwritten), data[ptr-1] is the freshest."""
    n = d["values"].shape[0]
    ptr, full = (int(x) for x in d["meta"][:2])
    if not full:
        return np.arange(n), "не заполнен, порядок естественный"
    return np.roll(np.arange(n), -(ptr % n)), f"кольцо, старейшая строка {ptr % n:,}"


def _load_ends(path, need):
    """The buffer trimmed to chunks from both edges: enough for `need` rows from each."""
    src, kind = buffer_io.resolve(path)
    if kind == "file":
        d = buffer_io.read_archive(src)
        return d, d["values"].shape[0]
    chunks = buffer_io.list_chunks(src)
    if not chunks:
        raise FileNotFoundError(f"в {src} нет кусков буфера")
    def take(seq):
        got, out = 0, []
        for it, p in seq:
            out.append((it, p)); got += buffer_io.chunk_rows(p)
            if got >= need: break
        return out
    total = sum(buffer_io.chunk_rows(p) for _, p in chunks)
    keep = {p: it for it, p in take(chunks)}
    keep.update({p: it for it, p in take(list(reversed(chunks)))})
    if len(keep) == len(chunks):
        return buffer_io.load_arrays(src), total
    tmp = tempfile.mkdtemp(prefix="ofc_")
    for p in keep:
        os.symlink(os.path.abspath(p), os.path.join(tmp, os.path.basename(p)))
    try:
        return buffer_io.load_arrays(tmp), total
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def load(path, dev):
    path, which = split_weights(path)
    raw = torch.load(path, map_location="cpu", weights_only=False)
    w = pick_state_dict(raw, which)
    net, sd = build_net_from_state_dict(w)
    res = net.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        # A silent loss of tensors has already cost the project a false conclusion
        # "the head is dead": the network back then was left with random weights.
        sys.exit(f"{path}: не сошлись веса, пропущено {len(res.missing_keys)}, "
                 f"лишних {len(res.unexpected_keys)}")
    return net.to(dev).eval()


@torch.no_grad()
def losses(net, data, dev):
    b, pol, wdl = data
    ps, vs = [], []
    for i in range(0, b.shape[0], 256):
        # On CPU bf16 autocast only slows things down, and precision is not tight there.
        with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(str(dev) != "cpu")):
            logits, wdl_logits, _, _ = net(b[i:i + 256].to(dev))
        ps.append(-(pol[i:i + 256].to(dev) * F.log_softmax(logits.float(), 1)).sum(1))
        vs.append(-(wdl[i:i + 256].to(dev) * F.log_softmax(wdl_logits.float(), 1)).sum(1))
    return torch.cat(ps).mean().item(), torch.cat(vs).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("buffer")
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--n", type=int, default=3072)
    # A run at 384 channels takes the whole GPU, so the check runs on CPU:
    # next to training it would otherwise fail with CUDA OOM.
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    # Only the N oldest and N newest rows are needed, while load_arrays pulls
    # the whole buffer: at a million positions that is 16 GB for 3072 rows. We take only
    # the chunks from the edges — through a directory of links, so the format parser is untouched.
    d, n_total = _load_ends(a.buffer, a.n)
    n = d["values"].shape[0]
    N = min(a.n, n // 3)
    order, how = age_order(d)
    old = slice_rows(d, order[:N])
    new = slice_rows(d, order[-N:])

    print(f"{n_total:,} позиций в буфере, по {N} самых старых и самых свежих\n")
    print(f"{'чекпоинт':<28} {'policy старые':>13} {'свежие':>8} "
          f"{'value старые':>13} {'свежие':>8} {'разрыв':>7}")
    for p in a.checkpoints:
        net = load(p, dev)
        po, vo = losses(net, old, dev)
        pn, vn = losses(net, new, dev)
        label = p.split("/")[-1] + ("" if p.endswith(":ema") else ":live")
        print(f"{label:<28} {po:>13.3f} {pn:>8.3f} "
              f"{vo:>13.3f} {vn:>8.3f} {vn / max(vo, 1e-6):>6.1f}x")
        del net
        torch.cuda.empty_cache()
    print("\nразрыв ~1x = обобщает, 2x+ = заучивает буфер")


if __name__ == "__main__":
    main()
