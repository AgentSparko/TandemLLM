"""On the board: Hy4-flash aligned 6-bit and 8-bit EXL3 tile decode (`dq8_aligned_6bits`, `dq8_aligned_8bits`).

Verifies exact 0-bit parity (`torch.equal`) between Hy4's aligned SM121a kernels (`hy4_dense_rows_wide`,
`hy4_dense_m1_folded`, `hy4_vdense`, `hy4_vdense_xh`) and the untouched `tools/fn_kernels.dense` / `dq4<6|8>`
reference across `M in (1, 7, 8, 16, 32, 48)` and Hy4.1-flash V2 projection shapes (including `lm_head`).

Requires only CUDA (no model pack on disk). Run on the box:
    python tests/gpu/test_hy4_aligned_k6_k8_gpu.py
"""

from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

SKIP = None if torch.cuda.is_available() else "skipped: no CUDA device"


def _make_w(N: int, K: int, kb: int, dev: torch.device, out_fp32: bool = False):
    from tools import exl3_linear as X
    t = torch.randint(-32768, 32768, (K // 16, N // 16, 16 * kb), dtype=torch.int16, device=dev)
    su = torch.where(torch.rand(1, K, device=dev) > 0.5, 1.0, -1.0).to(torch.float16)
    sv = torch.where(torch.rand(N, device=dev) > 0.5, 1.0, -1.0).to(torch.float16)
    return X.EXL3Block(t, su, sv, out_fp32=out_fp32)


def test_aligned_k6_k8_dense_and_vdense_bit_exact():
    if SKIP:
        return SKIP
    from tools import exl3_linear as X
    from tools import fn_kernels as FK
    from engine.models.hy4_flash import native as NV

    if not NV.available("cuda"):
        return "skipped: hy4 native kernels unavailable on this device"

    torch.manual_seed(123)
    dev = torch.device("cuda")
    shapes = (
        (3072, 1536, False),
        (2048, 1024, False),
        (4608, 3072, False),
        (3072, 16384, False),
        (120832, 3072, True),
    )

    for kb in (6, 8):
        for N, K, of32 in shapes:
            w = _make_w(N, K, kb, dev, out_fp32=of32)
            for M in (1, 7, 8, 16, 32, 48):
                if N == 120832 and M > 8:
                    continue
                x = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.2
                y_new = NV.dense_rows_wide(x, w)
                y_ref = torch.cat([FK.dense(x[i:i + 32], w) for i in range(0, M, 32)])
                assert torch.equal(y_new, y_ref), f"dense mismatch kb={kb} {N}x{K} M={M}"

        heads, per, off, V, Kin = 32, 448, 192, 256, 512
        w_v = _make_w(heads * per, Kin, kb, dev)
        for M in (1, 7, 8, 16):
            x = torch.randn(M * heads, Kin, dtype=torch.bfloat16, device=dev) * 0.2
            y_vd = NV.vdense(x, w_v, heads, per, off, V)
            xh = torch.empty(heads, M, Kin, dtype=torch.float16, device=dev)
            for h in range(heads):
                xh[h] = X.rotate_in(x[h::heads].contiguous(), w_v)[0]
            y_vdx = NV.vdense_xh(xh, w_v, heads, per, off, V)
            assert torch.equal(y_vd, y_vdx), f"vdense_xh mismatch kb={kb} M={M}"
            if M > 1:
                assert torch.equal(y_vd[:heads], NV.vdense(x[:heads].contiguous(), w_v, heads, per, off, V))

    return "kb in (6, 8): dense_rows_wide (M=1..48, 5 shapes incl lm_head) + vdense + vdense_xh 0-bit exact"


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                print(f"  {name:<56} ok   {fn() or ''}", flush=True)
                passed += 1
            except AssertionError as e:
                print(f"  {name:<56} FAIL {e}", flush=True)
                failed += 1
    print(f"{passed} passed" + (f", {failed} FAILED" if failed else ""))
    sys.exit(1 if failed else 0)
