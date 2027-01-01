"""Phase 3 verification tests: unified-memory MemAvailable, bounded Hy4 joint/pack graph reclaim,
model-agnostic PLAN_MARGIN gating, and multi-chunk joint_prefill + shared-prefix dedup (0-bit parity)."""

from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_layer_major_uses_memavailable_on_unified(monkeypatch):
    from engine.models.hy4_flash import layer_major as LM
    from tools import gpu as _gpu

    class FakeProf:
        unified_memory = True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (2 << 30, 128 << 30))
    monkeypatch.setattr(_gpu, "profile", lambda *a, **kw: FakeProf())
    monkeypatch.setattr(LM, "_mem_available_bytes", lambda: 30 << 30)
    from engine import cache as _cache
    monkeypatch.setattr(_cache, "cuda_stats", lambda *a: (0, 0))
    assert LM.rows_now(4096, 16384) == 16384


def test_metrics_unified_free_prefers_memavailable_on_unified(monkeypatch):
    from server.api import metrics
    from tools import gpu as _gpu

    class FakeProf:
        unified_memory = True

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (2 << 30, 128 << 30))
    monkeypatch.setattr(_gpu, "profile", lambda *a, **kw: FakeProf())
    monkeypatch.setattr(metrics, "_meminfo_available", lambda: float(31 << 30))
    assert metrics._unified_free() == float(31 << 30)


def test_hy4_joint_gc_bounds_and_drops():
    from engine.models.hy4_flash import dfly as D
    from engine.models.hy4_flash import engine as E

    assert E.JOINT_GRAPHS_MAX == 256
    assert D.PACK_GRAPHS_MAX == 128

    class FakeGraph:
        def __init__(self):
            self.reset_called = False
        def reset(self):
            self.reset_called = True

    class FakeFn:
        def __init__(self):
            self._jp = {"graphs": {("a", 0): FakeGraph(), ("b", 0): FakeGraph()}, "pool": object(),
                        "stats": {"flushes": 0}}
            self._pack_graphs = {"graphs": {(1, False): FakeGraph()}, "ptrs": {1: 2}, "pool": object(),
                                 "stats": {"flushes": 0}}
        drop_joint_graphs = E.Hy4FlashEngine.drop_joint_graphs

    fn = FakeFn()
    gc = E._Hy4JointGC(fn)
    gc.used()
    assert gc.graph_set.holding is True
    assert len(gc.graphs) == 3
    dropped = gc.drop()
    assert dropped == 3
    assert gc.graph_set.holding is False
    assert gc.graph_set.dropped is True
    assert len(fn._jp["graphs"]) == 0 and fn._jp["pool"] is None
    assert len(fn._pack_graphs["graphs"]) == 0 and len(fn._pack_graphs["ptrs"]) == 0


def test_joint_prefill_multichunk_and_shared_prefix_dedup(monkeypatch):
    from engine.models.hy4_flash import engine as E
    from engine.models.hy4_flash import joint_prefill as JP
    from tests.hy4_tiny import random_weights, tiny_config

    cfg = tiny_config()
    W, tables = random_weights(cfg, seed=1)
    eng = E.Hy4FlashEngine(cfg, W, tables, device="cpu", max_len=64)
    eng.prefill_v2 = True
    monkeypatch.setattr(E, "PREFILL_CHUNK", 16)
    monkeypatch.setattr(JP, "RUN_ROWS", 32)
    monkeypatch.setattr(JP, "ok", lambda fn, T, start, st: 1 <= T <= JP.MAX_JOINT_TOKENS)

    g = torch.Generator().manual_seed(99)
    shared = torch.randint(4, cfg.vocab_size - 4, (24,), generator=g)
    p0 = torch.cat((shared, torch.randint(4, cfg.vocab_size - 4, (14,), generator=g)))  # 38 (> 2 chunks)
    p1 = torch.cat((shared, torch.randint(4, cfg.vocab_size - 4, (10,), generator=g)))  # 34 (shares chunk 0!)
    p2 = torch.randint(4, cfg.vocab_size - 4, (20,), generator=g)                       # 20 (distinct prefix)

    # Sequential reference
    ref_sts, ref_out = [], []
    for p in (p0, p1, p2):
        st = eng.new_state(64)
        lg = eng.prefill(p, st)
        ref_sts.append(st)
        ref_out.append((lg, st.prompt_hidden.clone()))

    # Multi-chunk joint prefill with shared-prefix dedup
    j_sts = [eng.new_state(64) for _ in range(3)]
    j_out = JP.prefill_joint(eng, list(zip((p0, p1, p2), j_sts)))

    for idx, (rs, js, (rlg, rh), (jlg, jh)) in enumerate(zip(ref_sts, j_sts, ref_out, j_out)):
        assert js.length == rs.length, (idx, js.length, rs.length)
        assert torch.equal(jlg, rlg), f"logits mismatch job {idx}"
        assert torch.equal(jh, rh), f"hidden mismatch job {idx}"
        assert torch.equal(js.lat_all[:, :rs.length], rs.lat_all[:, :rs.length]), f"lat mismatch job {idx}"
        assert torch.equal(js.ik_all[:, :rs.length], rs.ik_all[:, :rs.length]), f"ik mismatch job {idx}"
        assert torch.equal(js.win_all, rs.win_all), f"win mismatch job {idx}"
        assert torch.equal(js.hist, rs.hist), f"hist mismatch job {idx}"
