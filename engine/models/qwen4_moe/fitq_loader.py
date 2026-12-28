"""FITQ 1.0/2.0 reader and decoder for Qwen4-MoE checkpoints.

The engine's other loaders read Hugging Face / ModelOpt / FP8 safetensors. This module reads either
a legacy single-file `model.fitq` pack (FITQ 1.0) or a `fitq_manifest.json` + sharded safetensors
folder (FITQ 2.0), validates container and shard bounds, and decodes tensors into the canonical
weights consumed by `engine/models/qwen4_moe/names.py`. Split-trellis rings, per-row scales,
Hadamard rotations, and sign vectors are reconstructed in the original basis before packing.

PLE n-gram tables remain compact: FITQ 2.0 `exact` shards are served host-mapped via
`ShardedSafetensorsNGramTable` (read-only mmap or pread+CLOCK), and `int8row` tables stay in
`FitqInt8RowTable` (uint8 codes + fp16 row scales). Routed experts are packed via the standard
`QWEN4_EXPERTS_FMT` path (defaulting to MXFP8 when `auto`).
"""

from __future__ import annotations

import json
import math
import mmap
import os
import struct
import time

import numpy as np
import torch

_FORMAT_MAGIC = b"FITQ"

# Format §6: name -> (V, L, kS, W, centre256, split, kS_c, f_bits, is_q2, sc, delta)
_CODE_TYPES = {
    "t2": dict(V=4, L=32, kS=8, W=16, c256=32347, split=False),
    "t2p5": dict(V=4, L=32, kS=10, W=20, c256=32347, split=False),
    "t3": dict(V=4, L=32, kS=12, W=24, c256=32347, split=False),
    "t3p5": dict(V=4, L=24, kS=14, W=28, c256=5376, split=True, kS_c=6, f_bits=2, is_q2=True, sc=1, delta=4),
    "t4": dict(V=4, L=32, kS=16, W=32, c256=7296, split=True, kS_c=8, f_bits=2, is_q2=False, sc=1, delta=4),
    "t5": dict(V=4, L=32, kS=20, W=40, c256=29312, split=True, kS_c=8, f_bits=3, is_q2=False, sc=4, delta=7),
    "t6": dict(V=4, L=32, kS=24, W=48, c256=28800, split=True, kS_c=8, f_bits=4, is_q2=False, sc=4, delta=3),
}
_V2_CODE_TYPES = {
    "fq0p5": dict(V=16, L=32, kS=8, W=4, c256=384, split=False, family="V16_LIN"),
    "fq0p75": dict(V=16, L=32, kS=12, W=6, c256=256, split=False, family="V16_TERN"),
    "fq1": dict(V=8, L=32, kS=8, W=8, c256=1920, split=False, family="U4_V8"),
    "fq1p25": dict(V=8, L=32, kS=10, W=10, c256=3840, split=False, family="Q2"),
    "fq1p5": dict(V=8, L=32, kS=12, W=12, c256=3840, split=False, family="Q2"),
    "fq1p75": dict(V=4, L=32, kS=7, W=14, c256=3840, split=False, family="Q2"),
    "fq2": dict(V=4, L=32, kS=8, W=16, c256=5760, split=False, family="Q3"),
    "fq2p5": dict(V=4, L=32, kS=10, W=20, c256=5760, split=False, family="Q3"),
    "fq3": dict(V=4, L=32, kS=12, W=24, kS_c=8, f_bits=1, c256=4864, split=True, family="Q2", sc=1, delta=8),
    "fq3p5": dict(V=4, L=24, kS=14, W=28, kS_c=6, f_bits=2, c256=5376, split=True, family="Q2", sc=1, delta=4),
    "fq4": dict(V=4, L=32, kS=16, W=32, kS_c=8, f_bits=2, c256=7296, split=True, family="Q3", sc=1, delta=4),
    "fq4p5": dict(V=4, L=32, kS=18, W=36, kS_c=10, f_bits=2, c256=7296, split=True, family="Q3", sc=1, delta=4),
    "fq5": dict(V=4, L=32, kS=20, W=40, kS_c=8, f_bits=3, c256=29312, split=True, family="Q3", sc=4, delta=7),
    "fq5p5": dict(V=4, L=24, kS=22, W=44, kS_c=6, f_bits=4, c256=24960, split=True, family="Q3", sc=3, delta=4),
    "fq6": dict(V=4, L=32, kS=24, W=48, kS_c=8, f_bits=4, c256=30720, split=True, family="Q4", sc=3, delta=4),
}
_SYA_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
_FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
_FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

_EXACT_NUMPY_DTYPES = {
    "BOOL": "u1",
    "U8": "u1",
    "I8": "i1",
    "U16": "<u2",
    "I16": "<i2",
    "U32": "<u4",
    "I32": "<i4",
    "U64": "<u8",
    "I64": "<i8",
    "F16": "<f2",
    "F32": "<f4",
    "F64": "<f8",
    "F8_E4M3": "u1",
    "F8_E5M2": "u1",
}


class FitqFormatError(ValueError):
    """A FITQ container or record that this decoder cannot read."""


def _align64(x: int) -> int:
    return (x + 63) & ~63


class FitqPack:
    """Memory-mapped FITQ 1.0 file with lightweight JSON header and part accessors."""

    def __init__(self, path: str):
        fitqs = []
        if os.path.isdir(path):
            fitqs = sorted(
                os.path.join(path, f)
                for f in os.listdir(path)
                if f.endswith(".fitq") and os.path.isfile(os.path.join(path, f))
            )
            if len(fitqs) != 1:
                raise FitqFormatError(f"expected exactly one .fitq in {path}, found {len(fitqs)}")
            path = fitqs[0]
        self.path = path
        self.size = os.path.getsize(path)
        self._fd = os.open(path, os.O_RDONLY)
        self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        try:
            pre = self._mm[:16]
            if len(pre) < 16 or pre[:4] != _FORMAT_MAGIC:
                raise FitqFormatError(f"{path}: not a FITQ 1.0 container")
            (cver,) = struct.unpack("<I", pre[4:8])
            (hbytes,) = struct.unpack("<Q", pre[8:16])
            if cver != 1 or (16 + hbytes) % 64 != 0 or 16 + hbytes > self.size:
                raise FitqFormatError(f"{path}: bad FITQ container header (version={cver}, H={hbytes})")
            text = self._mm[16:16 + hbytes].rstrip(b" ")
            if _align64(16 + len(text)) - 16 != hbytes:
                raise FitqFormatError(f"{path}: non-minimal FITQ header padding")
            header = json.loads(text.decode("utf-8"))
        except Exception:
            self.close()
            raise
        if set(header) != {"format", "meta", "tensors", "version"} or header["format"] != "FITQ" or header["version"] != 1:
            self.close()
            raise FitqFormatError(f"{path}: unsupported FITQ header")
        self.header = header
        self.meta = header["meta"]
        self.records = header["tensors"]
        self.payload0 = 16 + hbytes
        self._sign_cache: dict[str, np.ndarray] = {}

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
            self._mm = None
        fd = getattr(self, "_fd", None)
        if fd is not None:
            try:
                os.close(fd)
            except Exception:
                pass
            self._fd = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _part(self, name: str, part: str) -> tuple[int, int]:
        rec = self.records.get(name)
        if rec is None:
            raise FitqFormatError(f"missing FITQ tensor {name!r}")
        span = rec.get("parts", {}).get(part)
        if span is None:
            raise FitqFormatError(f"{name!r} has no part {part!r}")
        off, nbytes = int(span[0]), int(span[1])
        if off < 0 or nbytes < 0 or self.payload0 + off + nbytes > self.size:
            raise FitqFormatError(f"{name!r}.{part}: extent outside file")
        return self.payload0 + off, nbytes

    def part_numpy(self, name: str, part: str, dtype: str, count: int | None = None, *, copy: bool = True) -> np.ndarray:
        abs_off, nbytes = self._part(name, part)
        itemsize = np.dtype(dtype).itemsize
        if nbytes % itemsize:
            raise FitqFormatError(f"{name!r}.{part}: {nbytes} bytes not a multiple of {itemsize}")
        n = nbytes // itemsize
        if count is not None and count != n:
            raise FitqFormatError(f"{name!r}.{part}: expected {count} elements, found {n}")
        arr = np.frombuffer(self._mm, dtype=dtype, count=n, offset=abs_off)
        if not copy or arr.flags.writeable:
            return arr
        # CUDA .to() on a read-only mmap-backed array can fault on GB10 (observed with plain8);
        # a writable copy keeps every numpy -> Torch transfer safe.
        return arr.copy()

    def sign_bits(self, name: str) -> np.ndarray:
        cached = self._sign_cache.get(name)
        if cached is not None:
            return cached
        rec = self.records.get(name)
        if rec is None or rec.get("kind") != "signs":
            raise FitqFormatError(f"{name!r} is not a FITQ signs record")
        n = int(rec["n"])
        if n < 0:
            raise FitqFormatError(f"{name!r}: negative sign length {n}")
        need_words = (n + 31) // 32
        words = self.part_numpy(name, "bits", "<u4", copy=False)
        if words.size < need_words:
            raise FitqFormatError(f"{name!r}: expected at least {need_words} sign words, found {words.size}")
        idx = np.arange(n, dtype=np.int64)
        bits = ((words[idx >> 5] >> (idx & 31)) & np.uint32(1)).astype(np.uint8)
        self._sign_cache[name] = bits
        return bits

    def sign_vector(self, name: str | None, n: int, device) -> torch.Tensor | None:
        if name is None:
            return None
        bits = self.sign_bits(name)
        if bits.size != n:
            raise FitqFormatError(f"{name!r}: sign vector length {bits.size} != {n}")
        t = torch.from_numpy(bits).to(device=device)
        return torch.where(t.bool(), -1.0, 1.0).float()


class Fitq2Pack:
    """Memory-mapped FITQ 2.0 safetensors folder with manifest-driven part accessors."""

    version = 2

    def __init__(self, path: str):
        if not os.path.isdir(path):
            raise FitqFormatError(f"{path}: FITQ 2.0 expects a model folder with fitq_manifest.json")
        fitqs = sorted(
            f for f in os.listdir(path)
            if f.endswith(".fitq") and os.path.isfile(os.path.join(path, f))
        )
        if fitqs:
            raise FitqFormatError(f"{path}: ambiguous FITQ folder contains both fitq_manifest.json and {fitqs}")
        man = os.path.join(path, "fitq_manifest.json")
        if not os.path.isfile(man):
            raise FitqFormatError(f"{path}: no fitq_manifest.json")
        try:
            with open(man, "rb") as f:
                raw = f.read()
            hdr = json.loads(raw.decode("utf-8"))
        except Exception as e:
            raise FitqFormatError(f"{man}: cannot read FITQ 2.0 manifest ({e})") from e
        if (not isinstance(hdr, dict) or set(hdr) != {"format", "meta", "tensors", "tile_order", "version"}
                or hdr.get("format") != "FITQ" or hdr.get("version") != 2
                or hdr.get("tile_order") != "input_major" or not isinstance(hdr.get("meta"), dict)
                or not isinstance(hdr.get("tensors"), dict) or not hdr["tensors"]):
            raise FitqFormatError(f"{man}: unsupported FITQ 2.0 manifest header")
        meta = hdr["meta"]
        if meta.get("partial") is not None or meta.get("trim") is not None:
            raise FitqFormatError(f"{man}: partial/trimmed FITQ 2.0 checkpoints are not served")
        req = meta.get("required_features")
        if req:
            raise FitqFormatError(f"{man}: unsupported required_features {req!r}")
        shards = meta.get("shards")
        if not isinstance(shards, list) or not shards:
            raise FitqFormatError(f"{man}: missing meta.shards")
        self.path = man
        self.folder = path
        self.header = hdr
        self.meta = meta
        self.records = hdr["tensors"]
        self._fds: list[int] = []
        self._mms: list[mmap.mmap] = []
        self._shard_paths: list[str] = []
        self._locs: dict[tuple[int, str], tuple[int, int]] = {}
        self._sign_cache: dict[str, np.ndarray] = {}
        root_real = os.path.realpath(path)
        hf_blobs_real = (
            os.path.realpath(os.path.join(root_real, "..", "..", "blobs"))
            if os.path.basename(os.path.dirname(root_real)) == "snapshots"
            else None
        )
        try:
            for si, sh in enumerate(shards):
                rel = str(sh["file"])
                if not rel or os.path.isabs(rel) or ".." in rel.replace("\\", "/").split("/"):
                    raise FitqFormatError(f"{man}: meta.shards[{si}].file {rel!r} escapes model folder")
                fn = os.path.join(path, rel)
                fn_real = os.path.realpath(fn)
                in_root = os.path.commonpath([root_real, fn_real]) == root_real and fn_real != root_real
                in_hf_blobs = (
                    hf_blobs_real is not None
                    and os.path.islink(fn)
                    and os.path.commonpath([hf_blobs_real, fn_real]) == hf_blobs_real
                    and fn_real != hf_blobs_real
                )
                if not (in_root or in_hf_blobs):
                    raise FitqFormatError(f"{man}: meta.shards[{si}].file {rel!r} escapes model folder")
                self._shard_paths.append(fn_real)
                fd = os.open(fn_real, os.O_RDONLY)
                self._fds.append(fd)
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                self._mms.append(mm)
                if len(mm) < 8:
                    raise FitqFormatError(f"{fn}: truncated safetensors header")
                (hlen,) = struct.unpack_from("<Q", mm, 0)
                if hlen < 2 or 8 + hlen > len(mm):
                    raise FitqFormatError(f"{fn}: invalid safetensors header length {hlen}")
                try:
                    th = json.loads(mm[8:8 + hlen].decode("utf-8"))
                except Exception as e:
                    raise FitqFormatError(f"{fn}: invalid safetensors JSON ({e})") from e
                if not isinstance(th, dict):
                    raise FitqFormatError(f"{fn}: invalid safetensors header")
                data0 = 8 + hlen
                for tname, info in th.items():
                    if tname == "__metadata__":
                        continue
                    try:
                        a, b = info["data_offsets"]
                        a, b = int(a), int(b)
                    except Exception as e:
                        raise FitqFormatError(f"{fn}: tensor {tname!r} has no valid data_offsets") from e
                    if a < 0 or b < a or data0 + b > len(mm):
                        raise FitqFormatError(f"{fn}: tensor {tname!r} extents outside shard")
                    self._locs[(si, tname)] = (data0 + a, b - a)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for mm in reversed(self._mms):
            try:
                mm.close()
            except Exception:
                pass
        self._mms = []
        for fd in reversed(self._fds):
            try:
                os.close(fd)
            except Exception:
                pass
        self._fds = []

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def part_numpy(self, name: str, part: str, dtype: str, count: int | None = None, *, copy: bool = True) -> np.ndarray:
        rec = self.records.get(name)
        if rec is None:
            raise FitqFormatError(f"missing FITQ tensor {name!r}")
        st = rec.get("parts", {}).get(part)
        if not isinstance(st, str):
            raise FitqFormatError(f"{name!r} has no part {part!r}")
        si = int(rec.get("shard", -1))
        loc = self._locs.get((si, st))
        if loc is None:
            raise FitqFormatError(f"{name!r}.{part}: safetensors tensor {st!r} not in shard {si}")
        abs_off, nbytes = loc
        itemsize = np.dtype(dtype).itemsize
        if nbytes % itemsize:
            raise FitqFormatError(f"{name!r}.{part}: {nbytes} bytes not a multiple of {itemsize}")
        n = nbytes // itemsize
        if count is not None and count != n:
            raise FitqFormatError(f"{name!r}.{part}: expected {count} elements, found {n}")
        arr = np.frombuffer(self._mms[si], dtype=dtype, count=n, offset=abs_off)
        return arr if (not copy or arr.flags.writeable) else arr.copy()

    def sign_bits(self, name: str) -> np.ndarray:
        cached = self._sign_cache.get(name)
        if cached is not None:
            return cached
        rec = self.records.get(name)
        if rec is None or rec.get("kind") != "signs":
            raise FitqFormatError(f"{name!r} is not a FITQ signs record")
        n = int(rec["n"])
        if n < 0:
            raise FitqFormatError(f"{name!r}: negative sign length {n}")
        need_words = (n + 31) // 32
        words = self.part_numpy(name, "bits", "<u4", copy=False)
        if words.size < need_words:
            raise FitqFormatError(f"{name!r}: expected at least {need_words} sign words, found {words.size}")
        idx = np.arange(n, dtype=np.int64)
        bits = ((words[idx >> 5] >> (idx & 31)) & np.uint32(1)).astype(np.uint8)
        self._sign_cache[name] = bits
        return bits

    def sign_vector(self, name: str | None, n: int, device) -> torch.Tensor | None:
        if name is None:
            return None
        bits = self.sign_bits(name)
        if bits.size != n:
            raise FitqFormatError(f"{name!r}: sign vector length {bits.size} != {n}")
        t = torch.from_numpy(bits).to(device=device)
        return torch.where(t.bool(), -1.0, 1.0).float()


def _code_cfg(code: str) -> dict:
    ct = _V2_CODE_TYPES.get(code) or _CODE_TYPES.get(code)
    if ct is None:
        raise FitqFormatError(f"unsupported FITQ code type {code!r}")
    return ct


def _windows(words: torch.Tensor, ns: int, kS: int, L: int) -> torch.Tensor:
    """FITQ §6.1: L-bit tail-biting windows ending before each step boundary.

    `words` has shape [..., nw] with each word holding 32 MSB-first stream bits; the stream has
    `ns * kS` bits and is circular.
    """
    B = ns * kS
    if B % 32 != 0:
        raise FitqFormatError(f"tail-biting window stream length {B} must be a multiple of 32 bits")
    dev = words.device
    t = torch.arange(ns, device=dev, dtype=torch.int64)
    s0 = torch.remainder((t + 1) * kS - L, B)
    j = s0 >> 5
    off = s0 & 31
    w = words.to(torch.int64) & 0xFFFFFFFF
    wext = torch.cat((w, w[..., :1]), dim=-1)
    hi = wext[..., j]
    lo = wext[..., j + 1]
    comb = (hi << 32) | lo
    shift = 64 - off - L
    return (comb >> shift) & ((1 << L) - 1)


def _fine_words(wf: torch.Tensor, ns: int, f_bits: int) -> torch.Tensor:
    dev = wf.device
    t = torch.arange(ns, device=dev, dtype=torch.int64)
    w = wf.to(torch.int64) & 0xFFFFFFFF
    if f_bits == 1:
        vals = w[..., t >> 3]
        return (vals >> (t & 7)) & 0x01010101
    if f_bits == 2:
        vals = w[..., t >> 2]
        return (vals >> (2 * (t & 3))) & 0x03030303
    if f_bits == 4:
        vals = w[..., t >> 1]
        return (vals >> (4 * (t & 1))) & 0x0F0F0F0F
    if f_bits == 3:
        out = torch.empty(w.shape[:-1] + (ns,), dtype=torch.int64, device=dev)
        for s in range(8):
            pos = t[(t & 7) == s]
            g = pos >> 3
            if s == 0:
                vals = w[..., 3 * g] & 0x07070707
            elif s == 1:
                vals = (w[..., 3 * g] >> 3) & 0x07070707
            elif s == 2:
                vals = w[..., 3 * g + 1] & 0x07070707
            elif s == 3:
                vals = (w[..., 3 * g + 1] >> 3) & 0x07070707
            elif s == 4:
                vals = w[..., 3 * g + 2] & 0x07070707
            elif s == 5:
                vals = (w[..., 3 * g + 2] >> 3) & 0x07070707
            elif s == 6:
                vals = ((w[..., 3 * g] >> 6) & 0x03030303) | ((w[..., 3 * g + 1] >> 4) & 0x04040404)
            else:
                vals = ((w[..., 3 * g + 1] >> 7) & 0x01010101) | ((w[..., 3 * g + 2] >> 5) & 0x06060606)
            out[..., pos] = vals
        return out
    raise FitqFormatError(f"unsupported fine bit count {f_bits}")


def _v2_word_counts(ns: int, ct: dict) -> tuple[int, int]:
    kc = int(ct["kS_c"] if ct.get("split") else ct["kS"])
    wc = (ns * kc + 31) // 32
    fb = int(ct.get("f_bits", 0))
    if fb == 0:
        wf = 0
    elif fb == 1:
        wf = (ns + 7) // 8
    elif fb == 2:
        wf = (ns + 3) // 4
    elif fb == 3:
        wf = (3 * ns + 7) // 8
    elif fb == 4:
        wf = (ns + 1) // 2
    else:
        raise FitqFormatError(f"unsupported f_bits {fb}")
    return wc, wf


def _decode_rings_v2(words: torch.Tensor, nvals: int, code: str) -> torch.Tensor:
    ct = _V2_CODE_TYPES[code]
    V = int(ct["V"])
    if nvals % V:
        raise FitqFormatError(f"{code}: nvals {nvals} not divisible by {V}")
    ns = nvals // V
    kc = int(ct["kS_c"] if ct.get("split") else ct["kS"])
    wc, wf = _v2_word_counts(ns, ct)
    if words.shape[-1] != wc + wf:
        raise FitqFormatError(f"{code}: expected {wc + wf} words per {nvals}-value ring, got {words.shape[-1]}")
    dev = words.device
    state = _windows(words[..., :wc], ns, kc, int(ct["L"]))
    t = torch.arange(ns, device=dev, dtype=torch.int64)
    K0 = torch.tensor(_FITQ_K0, device=dev, dtype=torch.int64)[t & 3]
    K1 = torch.tensor(_FITQ_K1, device=dev, dtype=torch.int64)[t & 3]
    A = (state * K0) & 0xFFFFFFFF
    B = (state * K1) & 0xFFFFFFFF
    M = 0x0F0F0F0F
    fb = int(ct.get("f_bits", 0))
    fine = _fine_words(words[..., wc:], ns, fb) if fb else None
    family = ct["family"]
    nq = V // 4
    out = torch.empty(words.shape[:-1] + (ns, V), dtype=torch.uint8, device=dev)
    for qi in range(nq):
        if family == "V16_LIN":
            cw = (A >> (2 * qi)) & 0x03030303
        elif family == "V16_TERN":
            S = (A - ((A >> 1) & 0x55555555)) & 0xFFFFFFFF
            cw = (S >> (2 * qi)) & 0x03030303
        elif family == "U4_V8":
            cw = (A & M) if qi == 0 else ((A >> 4) & M)
        elif family == "Q2":
            X = A if qi == 0 else B
            cw = (X - 15 * ((X >> 4) & M)) & 0xFFFFFFFF
        elif family == "Q3":
            cw = ((A - 15 * ((A >> 4) & M)) + (B & M)) & 0xFFFFFFFF
        elif family == "Q4":
            cw = ((A - 15 * ((A >> 4) & M)) + (B - 15 * ((B >> 4) & M))) & 0xFFFFFFFF
        else:
            raise FitqFormatError(f"{code}: unsupported FITQ 2.0 family {family!r}")
        for e in range(4):
            cv = (cw >> (8 * e)) & 0xFF
            if fine is not None:
                fv = (fine >> (8 * e)) & 0xFF
                cv = (int(ct["sc"]) * cv + int(ct["delta"]) * fv) & 0xFF
            out[..., :, 4 * qi + e] = cv.to(torch.uint8)
    return out.reshape(words.shape[:-1] + (nvals,))


def decode_rings(words: torch.Tensor, nvals: int, code: str) -> torch.Tensor:
    """Decode `words [..., nvals/V * kS bits]` into uint8 values `[..., nvals]` (§6.1-§6.3)."""
    if code in _V2_CODE_TYPES:
        return _decode_rings_v2(words, nvals, code)
    ct = _code_cfg(code)
    V = int(ct["V"])
    if nvals % V:
        raise FitqFormatError(f"{code}: nvals {nvals} not divisible by {V}")
    ns = nvals // V
    dev = words.device
    t = torch.arange(ns, device=dev, dtype=torch.int64)
    if ct["split"]:
        kS_c = int(ct["kS_c"])
        B_c = ns * kS_c
        W_c = (B_c + 31) // 32
        if words.shape[-1] != int(ct["W"]):
            raise FitqFormatError(f"{code}: expected {ct['W']} words per {nvals}-value ring, got {words.shape[-1]}")
        state = _windows(words[..., :W_c], ns, kS_c, int(ct["L"]))
        K0 = torch.tensor(_FITQ_K0, device=dev, dtype=torch.int64)[t & 3]
        A = (state * K0) & 0xFFFFFFFF
        c = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F)
        if not ct["is_q2"]:
            K1 = torch.tensor(_FITQ_K1, device=dev, dtype=torch.int64)[t & 3]
            B_ = (state * K1) & 0xFFFFFFFF
            c = c + (B_ & 0x0F0F0F0F)
        fine = _fine_words(words[..., W_c:], ns, int(ct["f_bits"]))
        r = (int(ct["sc"]) * c + int(ct["delta"]) * fine) & 0xFFFFFFFF
    else:
        if words.shape[-1] != int(ct["W"]):
            raise FitqFormatError(f"{code}: expected {ct['W']} words per {nvals}-value ring, got {words.shape[-1]}")
        state = _windows(words, ns, int(ct["kS"]), int(ct["L"]))
        K = torch.tensor(_SYA_K, device=dev, dtype=torch.int64)[t & 3]
        r1 = (state * K) & 0xFFFFFFFF
        r = (((r1 & 0x87878787) * 0x11) + r1) & 0xFFFFFFFF
    out = torch.empty(words.shape[:-1] + (ns, V), dtype=torch.uint8, device=dev)
    for v in range(V):
        out[..., v] = ((r >> (8 * v)) & 0xFF).to(torch.uint8)
    return out.reshape(words.shape[:-1] + (nvals,))


def _fwht(x: torch.Tensor, block: int) -> torch.Tensor:
    """Block-wise Sylvester Hadamard (normalised by 1/sqrt(block)) on the last dimension."""
    if block <= 1:
        return x
    if (block & (block - 1)) != 0:
        raise FitqFormatError(f"Hadamard block {block} must be a power of two")
    n = int(x.shape[-1])
    if n % block:
        raise FitqFormatError(f"Hadamard block {block} does not divide {n}")
    lead = x.shape[:-1]
    y = x.reshape(-1, n // block, block)
    h = 1
    while h < block:
        y = y.reshape(-1, n // block, block // (2 * h), 2, h)
        a = y[..., 0, :]
        c = y[..., 1, :]
        y = torch.stack((a + c, a - c), dim=-2).reshape(-1, n // block, block)
        h *= 2
    return (y.reshape(*lead, n) * (1.0 / math.sqrt(block))).to(x.dtype)


def unrotate(
    w_rot: torch.Tensor,
    sign_in: torch.Tensor | None,
    rot_in: int,
    sign_out: torch.Tensor | None,
    rot_out: int,
) -> torch.Tensor:
    """Original-basis weights from the FITQ stored (rotated) basis (§7.2)."""
    x = w_rot.float()
    if rot_in > 1:
        x = _fwht(x, rot_in)
        if sign_in is not None:
            x = x * sign_in
    elif sign_in is not None:
        x = x * sign_in
    if rot_out > 1:
        xt = x.transpose(-1, -2)
        xt = _fwht(xt, rot_out)
        x = xt.transpose(-1, -2)
        if sign_out is not None:
            x = x * sign_out.unsqueeze(-1)
    elif sign_out is not None:
        x = x * sign_out.unsqueeze(-1)
    return x


def _signs_from_bits(bits_words: torch.Tensor, n: int) -> torch.Tensor:
    dev = bits_words.device
    idx = torch.arange(n, device=dev, dtype=torch.int64)
    w = bits_words.to(torch.int64) & 0xFFFFFFFF
    bits = (w[..., idx >> 5] >> (idx & 31)) & 1
    return torch.where(bits.bool(), -1.0, 1.0).float()


def _group_key(rec: dict) -> tuple:
    return (
        rec["kind"],
        rec.get("code"),
        tuple(rec["shape"]),
        float(rec.get("unit", 0.0)),
        int(rec.get("rot_in", 1)),
        int(rec.get("rot_out", 1)),
    )


def decode_matrix_group(
    pack: FitqPack | Fitq2Pack,
    entries: list[tuple[str, dict]],
    device,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode records that share shape, kind/code, unit and rotation into `[B, R, d]` original basis."""
    if not entries:
        raise FitqFormatError("empty decode group")
    name0, rec0 = entries[0]
    key = _group_key(rec0)
    for name, rec in entries[1:]:
        if _group_key(rec) != key:
            raise FitqFormatError(f"decode group mixes {name0!r} and {name!r}")
    kind, code, shape, unit, rot_in, rot_out = key
    if len(shape) != 2:
        raise FitqFormatError(f"{name0!r}: matrix shape {shape}")
    R, d = int(shape[0]), int(shape[1])
    if R <= 0 or d <= 0:
        raise FitqFormatError(f"{name0!r}: non-positive matrix shape {shape}")
    B = len(entries)
    dev = device

    v2 = getattr(pack, "version", 1) == 2
    srow_fmt = "<f4" if v2 else "<f2"
    if kind == "exact":
        return torch.stack([decode_exact(pack, name, dev).to(dtype) for name, _ in entries], dim=0).contiguous()
    if kind == "packed":
        ct = _code_cfg(code)
        if R % 16 or d % 16:
            raise FitqFormatError(f"{name0!r}: packed shape {shape} not 16-aligned")
        tiles = (R // 16) * (d // 16)
        w_words = int(ct["W"])
        host_words = np.empty((B, tiles, w_words), dtype=np.int32)
        host_srow = np.empty((B, R), dtype=np.float32)
        for i, (name, rec) in enumerate(entries):
            arr = pack.part_numpy(name, "streams", "<u4", count=tiles * w_words, copy=False)
            host_words[i] = arr.view(np.int32).reshape(tiles, w_words)
            host_srow[i] = pack.part_numpy(name, "s_row", srow_fmt, count=R, copy=False)
        words = torch.from_numpy(host_words).to(dev)
        if v2:
            # FITQ 2.0 stores input-major [K/16, N/16, W]; Tandem's tile decoder
            # consumes [N/16, K/16, W].
            words = words.reshape(B, d // 16, R // 16, w_words).permute(0, 2, 1, 3).reshape(B, tiles, w_words)
        q = decode_rings(words.reshape(B * tiles, w_words), 256, code)
        q = q.reshape(B, R // 16, d // 16, 16, 16).permute(0, 1, 3, 2, 4).reshape(B, R, d)
        srow = torch.from_numpy(host_srow).to(dev)
        w_rot = ((q.float() - float(ct["c256"]) / 256.0) * unit) * srow.unsqueeze(-1)
    elif kind == "plain8":
        host_q = np.empty((B, R, d), dtype=np.uint8)
        host_srow = np.empty((B, R), dtype=np.float32)
        for i, (name, rec) in enumerate(entries):
            host_q[i] = pack.part_numpy(name, "u8", "u1", count=R * d, copy=False).reshape(R, d)
            host_srow[i] = pack.part_numpy(name, "s_row", srow_fmt, count=R, copy=False)
        q = torch.from_numpy(host_q).to(dev)
        srow = torch.from_numpy(host_srow).to(dev)
        w_rot = srow.unsqueeze(-1) * (q.float() - 128.0)
    else:
        raise FitqFormatError(f"unsupported matrix kind {kind!r} for {name0!r}")

    # Out signs are a part of each matrix record (only stored for rot_out > 1).
    sign_out = None
    if rot_out > 1:
        out_words = np.empty((B, max(1, (R + 31) // 32)), dtype=np.uint32)
        for i, (name, rec) in enumerate(entries):
            w = pack.part_numpy(name, "out_signs", "<u4", count=out_words.shape[1], copy=False)
            out_words[i] = w
        out_bits = torch.from_numpy(out_words.view(np.int32)).to(dev)
        sign_out = _signs_from_bits(out_bits, R)

    # Input signs: a record can share a sign vector with its group; load per record when needed.
    sign_in = None
    if rot_in > 1:
        names = [rec.get("sign_in") for _, rec in entries]
        if all(n == names[0] for n in names):
            sign_in = pack.sign_vector(names[0], d, dev)
            if sign_in is not None:
                sign_in = sign_in.view(1, 1, d)
        else:
            rows = []
            for n in names:
                v = pack.sign_vector(n, d, dev)
                if v is None:
                    rows.append(torch.ones(d, device=dev, dtype=torch.float32))
                else:
                    rows.append(v)
            sign_in = torch.stack(rows, dim=0).view(B, 1, d)

    w = unrotate(w_rot, sign_in, rot_in, sign_out, rot_out)
    return w.to(dtype).contiguous()


def decode_exact(pack: FitqPack | Fitq2Pack, name: str, device) -> torch.Tensor:
    rec = pack.records[name]
    if rec["kind"] != "exact":
        raise FitqFormatError(f"{name!r}: not an exact record")
    dtype_name = rec.get("dtype")
    shape = tuple(int(x) for x in rec["shape"])
    if any(dim < 0 for dim in shape):
        raise FitqFormatError(f"{name!r}: invalid exact shape {shape}")
    expected_n = math.prod(shape) if shape else 1
    if dtype_name == "BF16":
        arr = pack.part_numpy(name, "data", "<u2", count=expected_n)
        t = torch.from_numpy(arr).view(torch.bfloat16).to(device=device)
    elif dtype_name == "F16":
        t = torch.from_numpy(pack.part_numpy(name, "data", "<f2", count=expected_n)).to(device=device)
    elif dtype_name == "F32":
        t = torch.from_numpy(pack.part_numpy(name, "data", "<f4", count=expected_n)).to(device=device)
    elif dtype_name == "F64":
        t = torch.from_numpy(pack.part_numpy(name, "data", "<f8", count=expected_n)).to(device=device)
    elif dtype_name in ("I64", "U64", "I32", "U32", "I16", "U16", "I8", "U8", "BOOL"):
        arr = pack.part_numpy(name, "data", _EXACT_NUMPY_DTYPES[dtype_name], count=expected_n)
        if dtype_name == "BOOL":
            t = torch.from_numpy(arr.astype(np.bool_)).to(device=device)
        else:
            t = torch.from_numpy(arr).to(device=device)
    elif dtype_name in ("F8_E4M3", "F8_E5M2"):
        # Raw FP8 bytes; only used for informational/vision records. Keep as uint8 bytes.
        t = torch.from_numpy(pack.part_numpy(name, "data", "u1", count=expected_n)).to(device=device)
    else:
        raise FitqFormatError(f"{name!r}: unsupported exact dtype {dtype_name!r}")
    return t.reshape(shape).contiguous()


class FitqInt8RowTable:
    """In-memory FITQ ``int8row`` lookup table: uint8 codes stored as value + 128, fp16 row scales."""

    def __init__(self, weight_u8: torch.Tensor, row_scale_f16: torch.Tensor):
        if weight_u8.ndim != 2:
            raise FitqFormatError("int8row table weight must be 2D")
        if row_scale_f16.ndim != 1 or row_scale_f16.shape[0] != weight_u8.shape[0]:
            raise FitqFormatError("int8row table row scale length mismatch")
        self.weight = weight_u8.contiguous()
        self.row_scale = row_scale_f16.contiguous()
        self.total_rows = int(weight_u8.shape[0])
        self.row_dim = int(weight_u8.shape[1])
        self.device_resident = True
        self.scale = None

    @property
    def device(self) -> torch.device:
        return self.weight.device

    def fetch_device(self, row_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        idx = row_ids.to(self.weight.device).reshape(-1)
        rows = self.weight.index_select(0, idx).float()
        sc = self.row_scale.index_select(0, idx).float()
        out = (rows - 128.0) * sc.unsqueeze(-1)
        return out.to(dtype).view(*row_ids.shape, self.row_dim).flatten(-2).contiguous()

    def fetch(self, row_ids, device, dtype: torch.dtype) -> torch.Tensor:
        idx = row_ids if torch.is_tensor(row_ids) else torch.as_tensor(row_ids, dtype=torch.long)
        idx = idx.to(dtype=torch.long, device=self.weight.device)
        out = self.fetch_device(idx, dtype)
        return out if out.device == torch.device(device) else out.to(device=device)

    def resident_files(self) -> list[str]:
        return []

    def resident_bytes(self) -> int:
        return 0

    def close(self) -> None:
        pass


def _canonical_record_name(name: str) -> str | None:
    if name.startswith(("model.visual.", "visual.", "vision_tower.", "audio.", "model.audio.")):
        return None
    if name.startswith("model.language_model."):
        return name[len("model.language_model."):]
    if name.startswith("model."):
        return name[len("model."):]
    if name.startswith("MTP."):
        return "mtp." + name[len("MTP."):]
    return name


def _load_ple_table(pack: FitqPack | Fitq2Pack, layer: int, device):
    from engine.models.qwen4_moe.ple import InMemoryNGramTable, ShardedSafetensorsNGramTable
    from engine.settings import SETTINGS as _S

    canon_prefix = f"layers.{layer}.ple.ple_embedding.ngram_embedding."
    shards: dict[int, str] = {}
    for name in pack.records:
        cname = _canonical_record_name(name)
        if cname is None or not cname.startswith(canon_prefix + "shard_") or not cname.endswith(".weight"):
            continue
        try:
            sid = int(cname[len(canon_prefix + "shard_"):-len(".weight")])
        except ValueError as e:
            raise FitqFormatError(f"{name!r}: invalid PLE shard id") from e
        shards[sid] = name
    if not shards:
        raise FitqFormatError(f"no PLE table shards for layer {layer}")
    ordered = [shards[i] for i in sorted(shards)]
    kinds = {pack.records[n]["kind"] for n in ordered}
    if len(kinds) != 1:
        raise FitqFormatError(f"layer {layer}: mixed PLE table shard kinds {sorted(kinds)}")
    kind = next(iter(kinds))
    if kind == "exact":
        if isinstance(pack, Fitq2Pack):
            st_shards: list[tuple[str, str]] = []
            for name in ordered:
                rec = pack.records[name]
                si = int(rec.get("shard", -1))
                if not (0 <= si < len(pack._shard_paths)):
                    raise FitqFormatError(f"{name!r}: invalid shard index {si}")
                tkey = rec.get("parts", {}).get("data")
                if not isinstance(tkey, str):
                    raise FitqFormatError(f"{name!r}: exact FITQ 2.0 PLE shard missing data part")
                st_shards.append((pack._shard_paths[si], tkey))
            ple_mode = (_S.get("QWEN4_PLE_MODE", "warm") or "warm").strip().lower()
            eff_mode = ple_mode if ple_mode in ("warm", "cold") else "warm"
            return ShardedSafetensorsNGramTable(st_shards, weight_scale=None, mode=eff_mode)
        parts = [decode_exact(pack, n, device) for n in ordered]
        return InMemoryNGramTable(torch.cat(parts, dim=0))
    if kind != "int8row":
        raise FitqFormatError(f"layer {layer}: unsupported PLE table shard kind {kind!r}")
    row_dim = int(pack.records[ordered[0]]["shape"][1])
    total = sum(int(pack.records[n]["shape"][0]) for n in ordered)
    u8 = torch.empty((total, row_dim), dtype=torch.uint8, device=device)
    scale = torch.empty((total,), dtype=torch.float16, device=device)
    at = 0
    for name in ordered:
        rec = pack.records[name]
        rows, cols = int(rec["shape"][0]), int(rec["shape"][1])
        if rows < 0 or cols != row_dim:
            raise FitqFormatError(f"{name!r}: inconsistent row shape ({rows}, {cols}) vs width {row_dim}")
        arr = pack.part_numpy(name, "u8", "u1", count=rows * cols)
        u8[at:at + rows].copy_(torch.from_numpy(arr.reshape(rows, cols)).to(device))
        arr = pack.part_numpy(name, "scale", "<f2", count=rows)
        scale[at:at + rows].copy_(torch.from_numpy(arr).to(device))
        at += rows
    return FitqInt8RowTable(u8, scale)


def _expert_part_for_prefix(name: str, experts_prefix: str) -> tuple[int, str] | None:
    if not name.startswith(experts_prefix):
        return None
    rest = name[len(experts_prefix):]
    try:
        e_s, part = rest.split(".", 1)
        e = int(e_s)
    except ValueError:
        return None
    if part.endswith(".weight"):
        part = part[:-len(".weight")]
    if part not in ("gate_up", "down"):
        return None
    return e, part


def _decode_expert_groups(
    pack: FitqPack | Fitq2Pack,
    expert_groups: dict[tuple, list[tuple[int, str, dict]]],
    num_experts: int,
    label: str,
    dev,
) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    for part in ("gate_up", "down"):
        sel_keys = [k for k in expert_groups if k[0] == part]
        if not sel_keys:
            continue
        shape = None
        seen: set[int] = set()
        for k in sel_keys:
            rec0 = expert_groups[k][0][2]
            shp = tuple(int(x) for x in rec0["shape"])
            shape = shp if shape is None else shape
            if shp != shape:
                raise FitqFormatError(f"{label} {part}: inconsistent expert shapes {shp} vs {shape}")
            for e, n, _ in expert_groups[k]:
                if not (0 <= e < num_experts):
                    raise FitqFormatError(f"{label} {part}: expert id {e} out of range 0..{num_experts - 1} ({n!r})")
                if e in seen:
                    raise FitqFormatError(f"{label} {part}: duplicate expert id {e} ({n!r})")
                seen.add(e)
        if len(seen) != num_experts:
            raise FitqFormatError(f"{label} {part}: found {len(seen)} unique experts, expected {num_experts}")
        out = torch.empty((num_experts,) + shape, dtype=torch.bfloat16, device=dev)
        for k in sorted(sel_keys, key=lambda x: str(x)):
            entries = expert_groups[k]
            entries.sort(key=lambda t: t[0])
            for start in range(0, len(entries), 32):
                chunk = entries[start:start + 32]
                decoded = decode_matrix_group(pack, [(n, r) for _, n, r in chunk], dev, torch.bfloat16)
                ids = torch.tensor([e for e, _, _ in chunk], dtype=torch.long, device=dev)
                out.index_copy_(0, ids, decoded)
        result[part] = out.contiguous()
    return result


def open_pack(path: str):
    """Open a FITQ 2.0 safetensors folder or legacy FITQ 1.0 .fitq container."""
    if os.path.isdir(path) and os.path.isfile(os.path.join(path, "fitq_manifest.json")):
        return Fitq2Pack(path)
    return FitqPack(path)


def load_fitq(
    cfg,
    snap: str,
    device,
    log=print,
    t0: float | None = None,
    experts_fmt: str | None = None,
    hc_int8: bool | None = None,
):
    """Load a FITQ folder into TandemEngine's canonical `LoadedQwen4Moe` (see `names.load`)."""
    # Imports are local so `names.py` can lazily import this module without a cycle.
    from engine.models.qwen4_moe import names as N
    from engine.models.qwen4_moe.ple import NGramHash, ShardedSafetensorsNGramTable
    from engine.settings import SETTINGS as _S

    if t0 is None:
        t0 = time.perf_counter()
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    experts_fmt = (_S.get("QWEN4_EXPERTS_FMT", "auto") if experts_fmt is None else experts_fmt) or "auto"
    experts_fmt = experts_fmt.strip().lower()
    if experts_fmt == "auto":
        # BF16 experts are ~64 GiB for this model and do not fit the serving profile. MXFP8 is the
        # closest 8-bit representation to the FITQ t6 body; callers can override with nvfp4/bf16.
        experts_fmt = "mxfp8"
    if hc_int8 is None:
        hc_int8 = (_S.get("QWEN4_HC_INT8", "0") or "0").strip() == "1"
    keep_fp32 = False

    pack = open_pack(snap)
    kinds: set[str] = {"fitq2" if getattr(pack, "version", 1) == 2 else "fitq"}
    W: dict = {}
    experts: dict[int, object] = {}
    ple_tables: dict[int, object] = {}
    ple_hashes: dict[int, object] = {}
    trace = os.environ.get("QWEN4_FITQ_TRACE", "0") == "1"

    def decode_one(name: str, rec: dict, target_dtype=torch.bfloat16):
        kind = rec["kind"]
        if kind == "exact":
            return decode_exact(pack, name, dev)
        if kind in ("plain8", "packed"):
            return decode_matrix_group(pack, [(name, rec)], dev, target_dtype)[0]
        raise FitqFormatError(f"unsupported record kind {kind!r} for {name!r}")

    try:
        # Bucket all records in a single O(N) pass before decoding layer by layer.
        non_layer_records: list[tuple[str, str, dict]] = []
        layer_records: list[list[tuple[str, str, dict]]] = [[] for _ in range(cfg.num_hidden_layers)]
        layer_expert_groups: list[dict[tuple, list[tuple[int, str, dict]]]] = [
            {} for _ in range(cfg.num_hidden_layers)
        ]
        mtp_records: list[tuple[str, str, dict]] = []
        mtp_expert_groups: dict[tuple, list[tuple[int, str, dict]]] = {}
        ple_stored_records: dict[int, dict[str, str]] = {}

        for name, rec in pack.records.items():
            if rec.get("kind") == "signs":
                continue
            cname = _canonical_record_name(name)
            if cname is None:
                continue
            if cname.startswith("mtp."):
                ep = _expert_part_for_prefix(cname, "mtp.layers.0.mlp.experts.")
                if ep is not None:
                    e, part = ep
                    key = (part,) + _group_key(rec)
                    mtp_expert_groups.setdefault(key, []).append((e, name, rec))
                else:
                    mtp_records.append((cname[len("mtp."):], name, rec))
                continue
            if cname.startswith("layers."):
                parts = cname.split(".", 2)
                try:
                    li = int(parts[1])
                except (IndexError, ValueError):
                    continue
                if not (0 <= li < cfg.num_hidden_layers):
                    continue
                ep = _expert_part_for_prefix(cname, f"layers.{li}.mlp.experts.")
                if ep is not None:
                    e, part = ep
                    key = (part,) + _group_key(rec)
                    layer_expert_groups[li].setdefault(key, []).append((e, name, rec))
                    continue
                if ".ple.ple_embedding.ngram_embedding." in cname:
                    continue
                matched_ple_buf = False
                for leaf in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
                    if cname == f"layers.{li}.ple.ple_embedding.{leaf}":
                        ple_stored_records.setdefault(li, {})[leaf] = name
                        matched_ple_buf = True
                        break
                if matched_ple_buf:
                    continue
                layer_records[li].append((cname, name, rec))
                continue
            non_layer_records.append((cname, name, rec))

        # Non-layer text tensors (embedding, final mixer, head).
        for cname, name, rec in non_layer_records:
            W[cname] = decode_one(name, rec)

        # Decode and pack one decoder layer at a time. Experts are decoded in groups of identical
        # code/shape/rotation, then placed into the 3D gate_up_proj/down_proj tensors the existing
        # `_pack_experts` path already consumes.
        for li in range(cfg.num_hidden_layers):
            for cname, name, rec in layer_records[li]:
                W[cname] = decode_one(name, rec)

            if layer_expert_groups[li]:
                dec = _decode_expert_groups(pack, layer_expert_groups[li], cfg.num_experts, f"layer {li}", dev)
                if "gate_up" in dec:
                    W[f"layers.{li}.mlp.experts.gate_up_proj"] = dec["gate_up"]
                if "down" in dec:
                    W[f"layers.{li}.mlp.experts.down_proj"] = dec["down"]
            N._pack_layer(
                cfg, W, experts, kinds, f"layers.{li}.", li, cfg.is_full(li),
                experts_fmt, cuda, hc_int8, keep_fp32,
            )
            if trace and log:
                log(f"[fitq] layer {li + 1}/{cfg.num_hidden_layers} decoded in {time.perf_counter() - t0:.1f}s")
            if cuda:
                torch.cuda.empty_cache()

        N._pack_hc(W, "hyper_connection_mixer.", False, cuda, hc_int8, keep_fp32)

        # Optional MTP head (`mtp.*`): decode dense/exact tensors and layer-0 routed experts, then
        # pack identically to `names.py` so `--drafter mtp` runs real MTP drafting on FITQ packs.
        mtp_raw: dict = {}
        mtp_experts: dict[int, object] = {}
        for mkey, name, rec in mtp_records:
            mtp_raw[mkey] = decode_one(name, rec)
        if mtp_expert_groups:
            dec = _decode_expert_groups(pack, mtp_expert_groups, cfg.num_experts, "mtp.layers.0", dev)
            if "gate_up" in dec:
                mtp_raw["layers.0.mlp.experts.gate_up_proj"] = dec["gate_up"]
            if "down" in dec:
                mtp_raw["layers.0.mlp.experts.down_proj"] = dec["down"]
        if mtp_raw and "layers.0.mlp.gate.weight" in mtp_raw:
            mtp_kinds: set[str] = set()
            N._pack_layer(cfg, mtp_raw, mtp_experts, mtp_kinds, "layers.0.", 0, True, experts_fmt, cuda, hc_int8, keep_fp32)
            N._pack_hc(mtp_raw, "hyper_connection_mixer.", False, cuda, hc_int8, keep_fp32)
            if trace and log:
                log(f"[fitq] MTP layer 0 decoded in {time.perf_counter() - t0:.1f}s")
            if cuda:
                torch.cuda.empty_cache()

        # PLE tables and hash constants (one PLE site in the reference Qwen4 layout).
        for li in cfg.ple_zero_layers:
            stored: dict[str, torch.Tensor] = {
                leaf: decode_exact(pack, rname, "cpu")
                for leaf, rname in ple_stored_records.get(li, {}).items()
            }
            ple_hashes[li] = NGramHash.from_config(cfg, ple_index=cfg.ple_index(li), stored=stored)
            tbl = _load_ple_table(pack, li, dev)
            ple_tables[li] = tbl
            if isinstance(tbl, ShardedSafetensorsNGramTable):
                kinds.add(f"ple-{tbl.kind}-{tbl.mode}")
            elif isinstance(tbl, FitqInt8RowTable):
                kinds.add("ple-int8row-dev")
            else:
                kinds.add("ple-dev")
            if trace and log:
                log(f"[fitq] PLE table layer {li} loaded in {time.perf_counter() - t0:.1f}s")
    finally:
        pack.close()

    loaded = N.LoadedQwen4Moe(
        W=W,
        experts=experts,
        ple_tables=ple_tables,
        ple_hashes=ple_hashes,
        mtp=mtp_raw,
        mtp_experts=mtp_experts,
        has_vision=False,
        notes="+".join(sorted(kinds)),
    )
    dt = time.perf_counter() - t0
    if log:
        log(f"[load] Qwen4-MoE ({loaded.notes}): FITQ {getattr(pack, 'version', 1)}.0 in {dt:.2f}s")
    return cfg, loaded, {"total_s": round(dt, 3), "notes": loaded.notes}
