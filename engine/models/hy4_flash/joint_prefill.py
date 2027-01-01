"""SPD-347: the prompts of a prefill burst in one pass, each prompt's rows bit for bit its own prefill's
(`Hy4FlashEngine.prefill` on the fixed-order prompt pass, `prefill_v2`, single- or multi-chunk up to 256k).

Prompts sent at once used to prefill one after another, each reading every layer's routed experts for its own rows. Here
the prompts go through the layers together in chunk waves of at most PREFILL_CHUNK rows per prompt: everything of a
layer up to its MLP runs a prompt at a time in the prompt's own order and state (`_v2_attn`: the Engram rows, the
hyper-connections, the attention on the prompt's own latents and read lists), and then each MoE layer's routed experts
run once over every prompt's rows (`NV.moe_grouped_hy4`: the pairs grouped by expert, a pair's output its own row's
whatever group or item it lands in). A layer's EXL3 slabs are decoded once for all of its prompts (tools/exl3_linear's
slab cache, cleared after the layer).

Multi-chunk bursts (up to MAX_JOINT_TOKENS = 262,144) step through chunk waves together so every slot amortizes
MoE expert weights across all active peers on every chunk, skipping `fn.head()` until each job's final chunk. When
two or more jobs start at `st.length == 0` with identical initial chunks, the shared prefix chunk is computed once on
the leader slot and copied bit-for-bit to its matching siblings.
"""

from __future__ import annotations

import torch

#: rows a joint wave run takes at most (two full chunks: two 4k chunks or four 2k ones in one MoE pass)
RUN_ROWS = 8192
#: max tokens per job accepted by multi-chunk joint prefill (256k context)
MAX_JOINT_TOKENS = 262144


def ok(fn, T: int, start: int, st) -> bool:
    """Whether a prompt of T rows at `start` on state `st` can join: fixed-order prompt pass on the device's kernels,
    text only, up to MAX_JOINT_TOKENS (not a one-token decode step)."""
    T, start = int(T), int(start)
    return bool(fn.prefill_v2 and fn.fused and st.mm is None and 1 <= T <= MAX_JOINT_TOKENS
                and not (T == 1 and start > 0) and start + T <= st.cap)


def runs(lens: list, cap: int) -> list:
    """The jobs' indices in order, cut into runs whose rows add up to at most `cap` (a job alone may fill one)."""
    out, cur, n = [], [], 0
    for i, T in enumerate(lens):
        if cur and n + int(T) > cap:
            out.append(cur)
            cur, n = [], 0
        cur.append(i)
        n += int(T)
    if cur:
        out.append(cur)
    return out


def _copy_chunk_state(src_st, dst_st, L0: int, L1: int, rr: int) -> None:
    """Copy exact state slices produced by chunk `[L0, L1)` from `src_st` to `dst_st` (0-bit identical)."""
    dst_st.lat_all[:, L0:L1].copy_(src_st.lat_all[:, L0:L1])
    dst_st.ik_all[:, L0:L1].copy_(src_st.ik_all[:, L0:L1])
    g0, g1 = L0 // rr, L1 // rr
    if g1 > g0:
        dst_st.gk_all[:, g0:g1].copy_(src_st.gk_all[:, g0:g1])
    dst_st.gk_dirty = src_st.gk_dirty
    dst_st.win_all.copy_(src_st.win_all)
    dst_st.hist.copy_(src_st.hist)
    if src_st.hist_host is not None:
        dst_st.hist_host = list(src_st.hist_host)
    if src_st.pick_layers:
        dst_st.pick_q.copy_(src_st.pick_q)
        dst_st.pick_ok.copy_(src_st.pick_ok)
        dst_st.picks_at = src_st.picks_at
    dst_st.length = L1


@torch.no_grad()
def prefill_joint(fn, jobs: list, ensures: list | None = None) -> list:
    """jobs [(tokens [T], state)], each `ok`, on distinct states -> [(logits fp32 [1, vocab], head inputs [T_last, H])]
    in order, every state left bit-equal to `fn.prefill(tokens, state)`.
    Optional `ensures` `[callable(end_rows)]` commits KV pages wave-by-wave before each chunk writes them."""
    from engine.models.hy4_flash import engine as E
    assert len({id(st) for _, st in jobs}) == len(jobs), "a state twice in one joint prefill"
    if not jobs:
        return []
    toks_cpu = [t.reshape(-1).to(torch.int64).cpu() for t, _ in jobs]
    sts = [st for _, st in jobs]
    chunk = E.PREFILL_CHUNK
    rr = fn.cfg.index_kpool
    n_jobs = len(jobs)
    offs = [0] * n_jobs
    out: list = [None] * n_jobs
    # Track exact prefix equivalence classes for jobs starting at st.length == 0 with delta == 0
    eq_key: list[tuple | None] = [() if (st.length == 0 and st.delta == 0) else None for st in sts]

    while any(offs[i] < int(toks_cpu[i].numel()) for i in range(n_jobs)):
        active = [i for i in range(n_jobs) if offs[i] < int(toks_cpu[i].numel())]
        slices = {i: toks_cpu[i][offs[i]:offs[i] + chunk] for i in active}
        is_last = {i: (offs[i] + int(slices[i].numel()) >= int(toks_cpu[i].numel())) for i in active}
        if ensures is not None:
            for i in active:
                ensures[i](int(sts[i].length) + int(slices[i].numel()))

        # Deduplicate identical prefix chunks among jobs sharing an identical prefix from 0
        leaders: list[int] = []
        followers: dict[int, list[int]] = {}
        seen_chunk: dict[tuple, int] = {}
        for i in active:
            t_bytes = slices[i].numpy().tobytes()
            if eq_key[i] is not None:
                k = (eq_key[i], int(sts[i].length), t_bytes)
                lead = seen_chunk.get(k)
                if lead is not None:
                    followers.setdefault(lead, []).append(i)
                    eq_key[i] = k
                    continue
                seen_chunk[k] = i
                eq_key[i] = k
            leaders.append(i)

        # Record L0 before running this wave so followers copy exact [L0, L1)
        from engine.models.hy4_flash import layer_major as LM
        wave_cap = LM.rows_now(chunk, RUN_ROWS) if len(leaders) > 1 else RUN_ROWS
        l0_map = {i: int(sts[i].length) for i in leaders}
        wave_res: dict[int, tuple] = {}
        for run in runs([int(slices[i].numel()) for i in leaders], wave_cap):
            run_ids = [leaders[k] for k in run]
            if len(run_ids) == 1:
                i = run_ids[0]
                want_head = is_last[i] or any(is_last[j] for j in followers.get(i, ()))
                lg = fn.prefill(slices[i], sts[i], head="last" if want_head else "none")
                wave_res[i] = (lg, sts[i].prompt_hidden)
            else:
                sub_jobs = [(slices[i], sts[i]) for i in run_ids]
                sub_heads = [is_last[i] or any(is_last[j] for j in followers.get(i, ())) for i in run_ids]
                for i, r in zip(run_ids, _joint(fn, sub_jobs, need_head=sub_heads)):
                    wave_res[i] = r

        # Apply follower copies and commit final outputs
        for i in leaders:
            lg, hidden = wave_res[i]
            L0 = l0_map[i]
            L1 = int(sts[i].length)
            if is_last[i]:
                out[i] = (lg, hidden)
            offs[i] += int(slices[i].numel())
            for j in followers.get(i, ()):
                _copy_chunk_state(sts[i], sts[j], L0, L1, rr)
                sts[j].prompt_hidden = hidden
                if is_last[j]:
                    out[j] = (lg.clone() if lg is not None else None, hidden.clone())
                offs[j] += int(slices[j].numel())

    return out


def _joint(fn, jobs: list, need_head: list[bool] | None = None) -> list:
    """One run of single-chunk jobs through every layer (see the module docstring)."""
    from tools import exl3_linear as X
    cfg = fn.cfg
    toks = [t.reshape(-1).to(torch.int64).cpu() for t, _ in jobs]
    begun = [fn._chunk_begin(t, st, read=False) for t, (_, st) in zip(toks, jobs)]
    # every prompt's Engram rows to the reader layer by layer (the reader takes its jobs in order)
    reads = [{} for _ in jobs]
    if fn.hashes:
        if fn._reader is None:
            from concurrent.futures import ThreadPoolExecutor
            fn._reader = ThreadPoolExecutor(1, thread_name_prefix="hy4-table-rows")
        for li in fn._elayers:
            for k, b in enumerate(begun):
                ids = fn.hashes[li].ids(b[5])
                reads[k][li] = fn._submit_engram(li, ids)
    cs = [fn._v2_begin(t, st, reads=r) for t, (_, st), r in zip(toks, jobs, reads)]
    pf8 = None
    if getattr(fn, "prefill_fp8", False):
        from engine.models.hy4_flash import prefill_fp8 as _PF8
        if _PF8.available(fn.device):
            pf8 = _PF8
            pf8.slab_cache_on()
    X.slab_cache_on()
    from engine.models.hy4_flash import native as NV
    try:
        with NV.pf_workspace():
            for li in range(cfg.num_hidden_layers):
                xs = []
                for c in cs:
                    xs.append(fn._v2_attn(c, li))
                if cfg.is_dense_mlp(li) or li not in fn.banks or not fn._experts_joinable([x for x, _ in xs]):
                    for c, (x, post) in zip(cs, xs):
                        c["pend"] = (fn._mlp_chunk_v2(x, li), post)
                else:
                    ys = fn._moe_joint([x for x, _ in xs], li)
                    for c, (x, post), y in zip(cs, xs, ys):
                        c["pend"] = (y, post)
                X.slab_cache_clear()
                if pf8 is not None:
                    pf8.slab_cache_clear()
                if li + 1 < cfg.num_hidden_layers:
                    fn._yield_layer()
    finally:
        X.slab_cache_off()
        if pf8 is not None:
            pf8.slab_cache_off()
    res = []
    for k, c in enumerate(cs):
        hidden = fn._v2_end(c)
        want = True if need_head is None else bool(need_head[k])
        res.append((fn.head(hidden[-1:]) if want else None, hidden))
    return res
