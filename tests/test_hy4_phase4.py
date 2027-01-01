"""Phase 4 serving hardening unit tests: lone-surrogate logprobs, large-slot affinity protection,
TextLoopGuard structured code/table false-positive immunity, and SegmentCache sub-message splits."""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_logprobs_formatter_handles_lone_surrogate():
    from server.logprobs import Formatter

    class SurrogateTok:
        def decode(self, ids, skip_special_tokens=False):
            return "\ud800abc"

    fmt = Formatter(SurrogateTok())
    text, raw = fmt.token(42)
    assert "abc" in text and isinstance(raw, list) and len(raw) >= 3


def test_take_side_protects_large_resident_slot_when_empty_slot_available():
    from server import slots as S

    class FakeRes:
        def __init__(self, valid, t_used):
            self.valid = valid
            self.t_used = t_used

    s0 = S.Slot(0, 1_000_000)
    s1 = S.Slot(1, 262_144)
    s2 = S.Slot(2, 262_144)
    # s1 holds a 20k resident conversation with older t_used; s2 is empty with newer t_used
    s1.values = {"resident": FakeRes(20_000, 100.0)}
    s2.values = {"resident": FakeRes(0, 200.0)}
    pool = S.Pool([s0, s1, s2])
    pool.lru = True

    got = pool.take_side(4096, owner="req1")
    assert got is s2, f"expected empty s2 to be taken before clobbering 20k s1, got slot {got.index if got else None}"
    pool.release_side(got)

    # When both hold >= AFF_NO_CLOBBER_MIN_LOSS, fall back to LRU (older t_used = s1)
    s2.values = {"resident": FakeRes(15_000, 200.0)}
    got2 = pool.take_side(4096, owner="req2")
    assert got2 is s1, f"expected LRU s1 when both slots are large, got slot {got2.index if got2 else None}"
    pool.release_side(got2)


def test_text_loop_guard_avoids_code_table_false_positives_and_catches_real_loops():
    from server.api import argloop

    # 1. Legitimate structured markdown table with repetitive columns should NOT trip novelty/periodic
    table = "\n".join(f"| item_{i:03d} | status_ok | module_core | pass | 0.0{i % 10}ms |" for i in range(80))
    assert argloop.check_text_loop(table, tokens=1200) is None

    # 2. Unclosed fenced code block with moderate repeated boilerplate (12x 190-char unit < 14x structured threshold)
    code_unit = ("    assert check_row_bounds(buf, row_idx, expected_val) is True  # verify row invariant\n"
                 "    assert check_col_bounds(buf, col_idx, expected_val) is True  # verify col invariant\n")
    assert len(code_unit) < 256
    code = "```python\n" + code_unit * 12
    assert argloop.check_text_loop(code, tokens=1200) is None

    # 3. Genuine verbatim prose loop MUST still fire (short period >= 8x & >= 2048 chars, and long period >= 4x)
    para = "The server needs to restart cleanly before continuing with the remaining steps of the deployment. " * 24
    v = argloop.check_text_loop(para, tokens=800)
    assert v is not None and v.rule == "periodic"
    long_para_unit = (
        "Verification failed because the checkpoint loader encountered an unexpected header offset while "
        "validating the layer-major shard alignment and requested a full retry of the prefill wave before "
        "resuming token generation across all active lanes cleanly and confirming every digest.\n"
    )
    assert len(long_para_unit) >= 256
    v2 = argloop.check_text_loop(long_para_unit * 5, tokens=800)
    assert v2 is not None and v2.rule == "periodic"


def test_segment_cache_submessage_splits_and_oversized_guard():
    from server.tokcache import SegmentCache

    class _Added:
        def __init__(self, content):
            self.content = content
            self.lstrip = self.rstrip = self.single_word = self.normalized = False

    class Toy:
        def __init__(self):
            self.added_tokens_decoder = {
                1000: _Added("<|im_start|>"),
                1001: _Added("<|im_end|>"),
                1002: _Added("<tool_response>"),
                1003: _Added("</tool_response>"),
            }
            self.calls = 0

        def __call__(self, text, add_special_tokens=False):
            self.calls += 1
            out, i = [], 0
            while i < len(text):
                for tid, at in self.added_tokens_decoder.items():
                    if text.startswith(at.content, i):
                        out.append(tid)
                        i += len(at.content)
                        break
                else:
                    out.append(ord(text[i]))
                    i += 1
            return {"input_ids": out}

    tok = Toy()
    seg = SegmentCache(tok, max_tokens=500)
    t1 = "<|im_start|>user\n<tool_response>LARGE_FILE_BODY_12345</tool_response>\nfirst question<|im_end|>\n"
    t2 = "<|im_start|>user\n<tool_response>LARGE_FILE_BODY_12345</tool_response>\nsecond question<|im_end|>\n"
    assert seg.encode(t1) == tok(t1)["input_ids"]
    hits0 = seg.report()["hits"]
    assert seg.encode(t2) == tok(t2)["input_ids"]
    assert seg.report()["hits"] > hits0, "shared <tool_response> body should hit SegmentCache even when trailing text changed"

    # Oversized single piece (> max_tokens) should not evict existing warm entries
    before_entries = len(seg._d)
    big = "<|im_start|>user\n" + ("x" * 600) + "<|im_end|>\n"
    assert seg.encode(big) == tok(big)["input_ids"]
    assert len(seg._d) >= before_entries


def test_reread_gate_refuses_cold_full_reread():
    from server import app as A

    old_chunk = A.STATE.get("prefix_chunk")
    old_mem = A.STATE.get("mem")
    old_pool = A.STATE.get("pool")
    A.STATE["prefix_chunk"] = 4096
    A.STATE["mem"] = None
    A.STATE["pool"] = None
    try:
        gate, _ = A._reread_gate("c1", n_prompt=36_000)
        # Normal pend (answer only: 200 rows) -> allowed
        assert gate(36_200, 200) is True
        # Normal 1-chunk anchor fallback (3,232 prompt rows + 200 answer rows) -> allowed
        assert gate(36_200, 3_432) is True
        # Cold fallback from row 0 (36,000 prompt rows + 200 answer rows) -> refused
        assert gate(36_200, 36_200) is False
        # Short prompt (< 1 chunk) cold re-read -> allowed
        gate_short, _ = A._reread_gate("c2", n_prompt=1_200)
        assert gate_short(1_400, 1_400) is True
        # Legacy caller without n_prompt -> still refuses > 2*chunk cold full re-read
        gate_legacy, _ = A._reread_gate("c3")
        assert gate_legacy(24_200, 24_200) is False
        assert gate_legacy(24_200, 300) is True
    finally:
        A.STATE["prefix_chunk"] = old_chunk
        A.STATE["mem"] = old_mem
        A.STATE["pool"] = old_pool


def test_unified_reclaim_headroom_and_prefill_step(monkeypatch):
    from types import SimpleNamespace
    from server import app as A
    from server import slots as S
    from engine import kvpool as KP
    from tools import gpu as GPU

    # 1. _unified_reclaim_headroom triggers only when unified_memory=True and MemAvailable < 22 GiB
    avail_seq = [19 << 30, 19 << 30, 23 << 30, 23 << 30]
    calls = []

    def fake_meminfo():
        v = avail_seq.pop(0) if len(avail_seq) > 1 else avail_seq[0]
        return {"MemAvailable": v}

    class FakePool:
        def __init__(self):
            self.stats = {"reclaims": 0, "reclaimed_bytes": 0}
            self.reclaimers = [
                ("caches", lambda want, owner: calls.append(("caches", want)) or (1 << 30)),
                ("written_side", lambda want, owner: calls.append(("written_side", want)) or (4 << 30)),
                ("idle_side", lambda want, owner: calls.append(("idle_side", want)) or (1 << 30)),
            ]

    monkeypatch.setattr(GPU, "profile", lambda: SimpleNamespace(unified_memory=True))
    monkeypatch.setattr(S, "read_meminfo", fake_meminfo)
    monkeypatch.setattr(A, "_try_empty_allocator", lambda why, blocking=False: (True, 0))
    monkeypatch.setattr(A, "_trim_host", lambda why: None)
    monkeypatch.setattr(KP, "POOL", FakePool())

    got = A._unified_reclaim_headroom("slot0", fwd=168_000)
    assert got == (4 << 30)
    assert [c[0] for c in calls] == ["written_side"], f"expected only written_side (not caches/idle_side), got {calls}"

    # When already >= 22 GiB, no reclaimers run
    calls.clear()
    avail_seq[:] = [24 << 30]
    assert A._unified_reclaim_headroom("slot0", fwd=168_000) == 0
    assert calls == []

    # 2. Hy4FlashEngine._prefill_step steps down to 2048 under tight unified memory (< 22 GiB)
    from engine.models.hy4_flash import engine as HE
    from engine.models.hy4_flash import layer_major as LM

    fake_fn = SimpleNamespace(
        device=SimpleNamespace(type="cuda"),
        UNIFIED_SUBCHUNK=HE.Hy4FlashEngine.UNIFIED_SUBCHUNK,
        UNIFIED_SUBCHUNK_AVAIL=HE.Hy4FlashEngine.UNIFIED_SUBCHUNK_AVAIL,
    )
    monkeypatch.setattr(LM, "_mem_available_bytes", lambda: 19 << 30)
    assert HE.Hy4FlashEngine._prefill_step(fake_fn, 4096) == 2048
    assert HE.Hy4FlashEngine._prefill_step(fake_fn, 1024) == 4096
    monkeypatch.setattr(LM, "_mem_available_bytes", lambda: 25 << 30)
    assert HE.Hy4FlashEngine._prefill_step(fake_fn, 4096) == 4096
    monkeypatch.setattr(GPU, "profile", lambda: SimpleNamespace(unified_memory=False))
    monkeypatch.setattr(LM, "_mem_available_bytes", lambda: 19 << 30)
    assert HE.Hy4FlashEngine._prefill_step(fake_fn, 4096) == 4096
