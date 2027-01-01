"""On the board: Hy4-flash mixed-rate EXL3 MoE kernels `(gu_kb, dn_kb)` across `(35,35)`, `(35,4)`, `(4,4)`, `(4,5)`.

Verifies exact 0-bit parity (`torch.equal`) between the specialized mixed-rate SM121a kernels and their
generic fallback paths across:
  * M=1 fused MoE (`hy4_moe_m1_fused` specialized vs `gu_kb=0, dn_kb=0`)
  * Wide decode/verify (`hy4_moe_gud_clamp_wide` and `hy4_moe_down_group_wide` for `M in (1, 8, 16, 32, 48)`)
  * Grouped prefill (`native.moe_grouped_hy4` with `hy4_prefill_gud_kb` + `pf_workspace` vs `fn_prefill_kernels.moe_grouped`)

Requires only CUDA (no model pack on disk). Run on the box:
    python tests/gpu/test_hy4_mixed_rate_moe_gpu.py
"""

from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

SKIP = None if torch.cuda.is_available() else "skipped: no CUDA device"


def _make_bank(H: int, I: int, E: int, gu_kb: int, dn_kb: int, dev: torch.device):
    from tools import fn_kernels as FK

    def rand_blk(Kin: int, N: int, kb: int):
        tw = (16 * (kb // 10) + 8) if kb >= 10 else 16 * kb
        t = torch.randint(-32768, 32768, (Kin // 16, N // 16, tw), dtype=torch.int16, device=dev)
        su = torch.where(torch.rand(Kin, device=dev) > 0.5, 1.0, -1.0).to(torch.float16)
        sv = torch.where(torch.rand(N, device=dev) > 0.5, 1.0, -1.0).to(torch.float16)
        return (t, su, sv)

    experts = [(rand_blk(H, I, gu_kb), rand_blk(H, I, gu_kb), rand_blk(I, H, dn_kb)) for _ in range(E)]
    return FK.MoEBank(experts, dev)


def test_mixed_rate_moe_kernels_bit_exact():
    if SKIP:
        return SKIP
    from tools import fn_prefill_kernels as FKP
    from engine.models.hy4_flash import native as NV

    if not NV.available("cuda") or not NV.moe_wide_ok():
        return "skipped: hy4 native wide MoE kernels unavailable on this device"

    torch.manual_seed(42)
    dev = torch.device("cuda")
    H, I, E, KK = 1024, 512, 16, 4
    clamp = 7.0
    mod = NV._module()
    pairs = ((35, 35), (35, 4), (4, 4), (4, 5))

    for gu_kb, dn_kb in pairs:
        bank = _make_bank(H, I, E, gu_kb, dn_kb, dev)
        assert NV._bank_pair(bank) == (gu_kb, dn_kb), (gu_kb, dn_kb, NV._bank_pair(bank))
        kbmax = bank.ks[-1]

        # 1. M=1 fused
        x1 = torch.randn(1, H, dtype=torch.bfloat16, device=dev) * 0.2
        idx1 = torch.tensor([1, 5, 9, 13], dtype=torch.int32, device=dev)
        xs = torch.empty(KK, 2, H, dtype=torch.float16, device=dev)
        xd = torch.empty(KK, I, dtype=torch.float16, device=dev)
        yd_spec = torch.empty(KK, H, dtype=torch.float32, device=dev)
        yd_gen = torch.empty(KK, H, dtype=torch.float32, device=dev)
        mod.hy4_moe_m1_fused(x1, idx1, bank.tr, bank.kb, bank.su, bank.sv, xs, xd, yd_spec, kbmax, clamp, gu_kb, dn_kb)
        mod.hy4_moe_m1_fused(x1, idx1, bank.tr, bank.kb, bank.su, bank.sv, xs, xd, yd_gen, kbmax, clamp, 0, 0)
        assert torch.equal(yd_spec, yd_gen), f"M=1 mismatch for {(gu_kb, dn_kb)}"

        # 2. Wide decode/verify (GR=8 and GR=16)
        for M in (1, 8, 16, 32, 48):
            xm = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.2
            idxm = torch.stack([torch.randperm(E, device=dev, dtype=torch.int32)[:KK] for _ in range(M)])
            P = M * KK
            gr = 8 if M <= 16 else 16
            gt, ng = NV.moe_sort_groups_wide(idxm, E, gr)
            xs_m = torch.empty(P, 2, H, dtype=torch.float16, device=dev)
            NV.moe_gu_stage_grouped(xm, gt, ng, KK, P, bank, xs_m)
            xd_spec = torch.empty(P, I, dtype=torch.float16, device=dev)
            xd_gen = torch.empty(P, I, dtype=torch.float16, device=dev)
            mod.hy4_moe_gud_clamp_wide(gt, ng, bank.tr, bank.kb, bank.su, bank.sv, xs_m, xd_spec, kbmax, clamp, gr, P, gu_kb)
            mod.hy4_moe_gud_clamp_wide(gt, ng, bank.tr, bank.kb, bank.su, bank.sv, xs_m, xd_gen, kbmax, clamp, gr, P, 0)
            assert torch.equal(xd_spec, xd_gen), f"GUD wide mismatch for {(gu_kb, dn_kb)} M={M}"

            yd_spec = torch.empty(P, H, dtype=torch.float32, device=dev)
            yd_gen = torch.empty(P, H, dtype=torch.float32, device=dev)
            mod.hy4_moe_down_group_wide(gt, ng, bank.tr, bank.kb, bank.su, bank.sv, xd_spec, yd_spec, kbmax, gr, P, dn_kb)
            mod.hy4_moe_down_group_wide(gt, ng, bank.tr, bank.kb, bank.su, bank.sv, xd_spec, yd_gen, kbmax, gr, P, 0)
            assert torch.equal(yd_spec, yd_gen), f"DOWN wide mismatch for {(gu_kb, dn_kb)} M={M}"

        # 3. Grouped prefill (hy4_prefill_gud_kb + pf_workspace aliasing vs FKP.moe_grouped)
        for M in (128, 512, 1024):
            xm = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.2
            idxm = torch.stack([torch.randperm(E, device=dev, dtype=torch.int32)[:KK] for _ in range(M)])
            with NV.pf_workspace():
                y_hy4 = NV.moe_grouped_hy4(xm, idxm, bank, clamp)
            y_ref = FKP.moe_grouped(xm, idxm, bank, clamp=clamp)
            assert torch.equal(y_hy4, y_ref), f"prefill grouped mismatch for {(gu_kb, dn_kb)} M={M}"

    return f"4 mixed-rate pairs {pairs}: M=1, wide M=1..48, prefill M=128..1024 0-bit exact"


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
