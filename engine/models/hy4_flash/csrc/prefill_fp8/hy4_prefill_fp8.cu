// ---------------------------------------------------------------------------------------------
// Hy4-flash opt-in SM121a native FP8 E4M3 prefill kernels (dense EXL3 + hybrid FP8 routed MoE).
//
// EXL3 mul1 exact fixed-scale property:
//   Across all 65,536 16-bit trellis windows, Wi in [-3.453125, +3.34765625], so
//   Wi * 128.0 in [-442.0, +428.5] <= 448.0 (exact E4M3 finite range, exact inverse 1/128.0,
//   zero weight-side amax reduction, halves slab memory vs FP16).
//
// Hybrid FP8 MoE prefill (2x4-warp WM=2, WN=4, WK=1 -> <=128 regs = 2 CTAs/SM, BM=64 & BM=128):
//   - Zero-shuffle K-bijection packing: EXL3 dq_tile yields k-indices [2t, 2t+1, 2t+8, 2t+9]
//     for each lane (col=lane>>2, t=lane&3). Packing activations in the identical K-bijection
//     lets mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 run directly on decoded weights
//     with zero warp shuffles and zero SMEM transpose.
//   - Shared 3-stage trellis pipeline across all 8 warps (<=6 KiB stage SMEM, 4x less traffic).
//   - Exact BF16 SwiGLU clamp + SiLU + down-stage WHT -> exact FP16 XD -> 2x4-warp exact FP16 Down.
//
// Bit-window extraction & mul1 decode follow exllamav3 (MIT License).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace {

struct FragB { uint32_t r[2]; };

constexpr float RSQRT128 = 0.08838834764831845f;
constexpr float INV128 = 0.0078125f;
constexpr float RSQRT128_INV128 = RSQRT128 * INV128;

__device__ __forceinline__ uint32_t fshift(const uint32_t b, const uint32_t a, int shift) {
    uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
    return (uint32_t)(merged >> shift);
}

#define FSHF_IMM(dst, lo, hi, imm) asm("shf.r.wrap.b32 %0, %1, %2, " #imm ";" : "=r"(dst) : "r"(lo), "r"(hi))
#define BFE16_IMM(dst, src, imm) asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))

__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ uint32_t dec2(uint32_t w0, uint32_t w1) {
    uint32_t x0 = (w0 & 0xffffu) * 0x83DCD12Du;
    uint32_t x1 = (w1 & 0xffffu) * 0x83DCD12Du;
    uint32_t s0 = __dp4a(x0, 0x01010101u, 0x6400u);
    uint32_t s1 = __dp4a(x1, 0x01010101u, 0x6400u);
    __half2 h = __halves2half2(__ushort_as_half((unsigned short)s0), __ushort_as_half((unsigned short)s1));
    __half2 r = __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
    return *reinterpret_cast<uint32_t*>(&r);
}

__host__ __device__ constexpr int tile_u32(int bits) {
    return bits >= 10 ? 8 * (bits / 10) + 4 : 8 * bits;
}

template <int bits>
__device__ __forceinline__ void dq4(const uint32_t* ptr, int t_offset, FragB& frag) {
    int b0 = (t_offset + 257) * bits - 16;
    int b1 = b0 + 3 * bits;
    int b2 = b1 + 16;
    int i0 = b0 / 32;
    int i2 = (b2 - 1) / 32;
    int s2 = (i2 + 1) * 32 - b2;
    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i2 % (bits * 256 / 32)];
    uint32_t w3 = fshift(b, a, s2);
    uint32_t w2 = fshift(b, a, s2 + bits);
    uint32_t w1 = fshift(b, a, s2 + bits * 2);
    uint32_t w0 = fshift(b, a, s2 + bits * 3);
    frag.r[0] = dec2(w0, w1);
    frag.r[1] = dec2(w2, w3);
}

template <int bits>
__device__ __forceinline__ void dq2x2(const uint32_t* ptr, int t_offset, FragB& frag) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int b0 = (t_offset + 2 * i + 257) * bits - 16;
        int b1 = b0 + 1 * bits;
        int b2 = b1 + 16;
        int i0 = b0 / 32;
        int i2 = (b2 - 1) / 32;
        int s2 = (i2 + 1) * 32 - b2;
        uint32_t a = ptr[i0 % (bits * 256 / 32)];
        uint32_t b = ptr[i2 % (bits * 256 / 32)];
        uint32_t w1 = fshift(b, a, s2);
        uint32_t w0 = fshift(b, a, s2 + bits);
        frag.r[i] = dec2(w0, w1);
    }
}

template <int bits, int align>
__device__ __forceinline__ void dq8(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1) {
    int b1 = (t_offset + 257) * bits;
    int b0 = b1 - 16;
    int b2 = b1 + bits * 7;
    int i0 = b0 / 32;
    int i2 = (b2 - 1) / 32;
    int s2 = (i2 + 1) * 32 - b2;
    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i2 % (bits * 256 / 32)];
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (align == 1) {
        w7 = fshift(b, a, s2);            w6 = fshift(b, a, s2 + bits);
        w5 = fshift(b, a, s2 + bits * 2); w4 = fshift(b, a, s2 + bits * 3);
        w3 = fshift(b, a, s2 + bits * 4); w2 = fshift(b, a, s2 + bits * 5);
        w1 = fshift(b, a, s2 + bits * 6); w0 = fshift(b, a, s2 + bits * 7);
    }
    if constexpr (align == 4) {
        w7 = fshift(b, a, s2); w6 = w7 >> bits; w5 = w6 >> bits; w4 = w5 >> bits;
        w3 = fshift(b, a, s2 + bits * 4); w2 = w3 >> bits; w1 = w2 >> bits; w0 = w1 >> bits;
    }
    frag0.r[0] = dec2(w0, w1); frag0.r[1] = dec2(w2, w3);
    frag1.r[0] = dec2(w4, w5); frag1.r[1] = dec2(w6, w7);
}

__device__ __forceinline__ void dq8_aligned_2bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1) {
    uint32_t i0, i1, a, b, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 4;
    i0 = (i1 + 15) & 15;
    a = ptr[i0];
    b = ptr[i1];
    b = fshift(b, a, ((~t_offset) & 8) << 1);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 2);  BFE16_IMM(w5, b, 4);  BFE16_IMM(w4, b, 6);
    BFE16_IMM(w3, b, 8);  BFE16_IMM(w2, b, 10); BFE16_IMM(w1, b, 12); BFE16_IMM(w0, b, 14);
    frag0.r[0] = dec2(w0, w1); frag0.r[1] = dec2(w2, w3);
    frag1.r[0] = dec2(w4, w5); frag1.r[1] = dec2(w6, w7);
}

__device__ __forceinline__ void dq8_aligned_4bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1) {
    uint32_t i0, i1, a, b, s, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 3;
    i0 = (i1 + 31) & 31;
    a = ptr[i0];
    b = ptr[i1];
    FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 4); BFE16_IMM(w5, b, 8); BFE16_IMM(w4, b, 12); BFE16_IMM(w3, b, 16);
    w2 = s & 0xffff;
    BFE16_IMM(w1, s, 4); BFE16_IMM(w0, s, 8);
    frag0.r[0] = dec2(w0, w1); frag0.r[1] = dec2(w2, w3);
    frag1.r[0] = dec2(w4, w5); frag1.r[1] = dec2(w6, w7);
}

__device__ __forceinline__ void dq8_aligned_6bits(const uint32_t* ptr, int lane, FragB& f0, FragB& f1) {
    const int idx = (lane * 3) >> 1;
    const uint32_t u0 = ptr[idx];
    const uint32_t u1 = ptr[idx + 1];
    const uint32_t prev = __shfl_sync(0xffffffffu, u1, (lane - 1) & 31);
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if ((lane & 1) == 0) {
        FSHF_IMM(w3, u0, prev, 8);  FSHF_IMM(w2, u0, prev, 14);
        FSHF_IMM(w1, u0, prev, 20); FSHF_IMM(w0, u0, prev, 26);
        FSHF_IMM(w7, u1, u0, 16);   FSHF_IMM(w6, u1, u0, 22);
        FSHF_IMM(w5, u1, u0, 28);   w4 = u0 >> 2;
    } else {
        FSHF_IMM(w3, u1, u0, 24);   FSHF_IMM(w2, u1, u0, 30);
        w1 = u0 >> 4;               w0 = u0 >> 10;
        w7 = u1;                    FSHF_IMM(w6, u1, u0, 6);
        FSHF_IMM(w5, u1, u0, 12);   FSHF_IMM(w4, u1, u0, 18);
    }
    f0.r[0] = dec2(w0, w1); f0.r[1] = dec2(w2, w3);
    f1.r[0] = dec2(w4, w5); f1.r[1] = dec2(w6, w7);
}

__device__ __forceinline__ void dq8_aligned_8bits(const uint32_t* ptr, int lane, FragB& f0, FragB& f1) {
    const uint2 bc = *reinterpret_cast<const uint2*>(ptr + (lane << 1));
    const uint32_t a = __shfl_sync(0xffffffffu, bc.y, (lane - 1) & 31);
    uint32_t w0, w2, w4, w6;
    FSHF_IMM(w0, bc.x, a, 24);
    const uint32_t w1 = bc.x >> 16;
    BFE16_IMM(w2, bc.x, 8);
    const uint32_t w3 = bc.x;
    FSHF_IMM(w4, bc.y, bc.x, 24);
    const uint32_t w5 = bc.y >> 16;
    BFE16_IMM(w6, bc.y, 8);
    const uint32_t w7 = bc.y;
    f0.r[0] = dec2(w0, w1); f0.r[1] = dec2(w2, w3);
    f1.r[0] = dec2(w4, w5); f1.r[1] = dec2(w6, w7);
}

__device__ __forceinline__ uint32_t shf_r_wrap(uint32_t lo, uint32_t hi, uint32_t shift) {
    uint32_t out;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(shift));
    return out;
}

__device__ __forceinline__ void dq35_prep(int lane, uint32_t& p0, uint32_t& p1) {
    auto pack = [&](int off) -> uint32_t {
        const uint32_t bm1 = (uint32_t)(lane * 28 + off - 1);
        const uint32_t i_hi_raw = bm1 >> 5;
        const uint32_t i_lo_raw = i_hi_raw - 1;
        const uint32_t s = 31u - (bm1 & 31u);
        const uint32_t i_lo = i_lo_raw >= 28u ? (i_lo_raw - 28u) : i_lo_raw;
        const uint32_t i_hi = i_hi_raw >= 28u ? (i_hi_raw - 28u) : i_hi_raw;
        return i_lo | (i_hi << 8) | (s << 16);
    };
    p0 = pack(910);
    p1 = pack(924);
}

__device__ __forceinline__ void dq8_frac35_fast(const uint32_t* ptr, uint32_t p0, uint32_t p1,
                                                FragB& frag0, FragB& frag1) {
    const uint32_t lo0 = shf_r_wrap(ptr[(p0 >> 8) & 31u], ptr[p0 & 31u], p0 >> 16);
    frag0.r[0] = dec2(lo0 >> 11, lo0 >> 7);
    frag0.r[1] = dec2(lo0 >> 4, lo0);
    const uint32_t lo1 = shf_r_wrap(ptr[(p1 >> 8) & 31u], ptr[p1 & 31u], p1 >> 16);
    frag1.r[0] = dec2(lo1 >> 11, lo1 >> 7);
    frag1.r[1] = dec2(lo1 >> 4, lo1);
}

__device__ __forceinline__ void dq5_prep(int lane, uint32_t& p0, uint32_t& p1) {
    auto pack = [&](int t_off) -> uint32_t {
        const uint32_t b2 = (uint32_t)((t_off + 260) * 5);
        const uint32_t i2_raw = (b2 - 1u) >> 5;
        const uint32_t i0_raw = ((uint32_t)((t_off + 257) * 5 - 16)) >> 5;
        const uint32_t s = ((i2_raw + 1u) << 5) - b2;
        const uint32_t i0 = i0_raw >= 40u ? (i0_raw - 40u) : i0_raw;
        const uint32_t i2 = i2_raw >= 40u ? (i2_raw - 40u) : i2_raw;
        return i0 | (i2 << 8) | (s << 16);
    };
    p0 = pack(lane * 8);
    p1 = pack(lane * 8 + 4);
}

__device__ __forceinline__ void dq8_5bits_fast(const uint32_t* ptr, uint32_t p0, uint32_t p1,
                                               FragB& frag0, FragB& frag1) {
    const uint32_t lo0 = shf_r_wrap(ptr[(p0 >> 8) & 63u], ptr[p0 & 63u], p0 >> 16);
    frag0.r[0] = dec2(lo0 >> 15, lo0 >> 10);
    frag0.r[1] = dec2(lo0 >> 5, lo0);
    const uint32_t lo1 = shf_r_wrap(ptr[(p1 >> 8) & 63u], ptr[p1 & 63u], p1 >> 16);
    frag1.r[0] = dec2(lo1 >> 15, lo1 >> 10);
    frag1.r[1] = dec2(lo1 >> 5, lo1);
}

template <int KA>
__device__ __forceinline__ void dq8_frac(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1) {
    constexpr int NW = 8 * KA + 4, R = 32 * NW;
    const int s0 = ((t_offset + 1) * KA + (t_offset >> 1) - 16 + R) % R;
    const int i0 = s0 >> 5, o0 = s0 & 31;
    const uint32_t a = ptr[i0], b = ptr[(i0 + 1) % NW], c = ptr[(i0 + 2) % NW];
    uint32_t w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = o0 + j * KA + ((j + 1) >> 1);
        w[j] = r < 32 ? fshift(b, a, 48 - r) : fshift(c, b, 80 - r);
    }
    frag0.r[0] = dec2(w[0], w[1]); frag0.r[1] = dec2(w[2], w[3]);
    frag1.r[0] = dec2(w[4], w[5]); frag1.r[1] = dec2(w[6], w[7]);
}

template <int bits>
__device__ __forceinline__ void dq_tile_lane(const uint32_t* ptr, int lane, FragB& f0, FragB& f1) {
    if constexpr (bits == 8) dq8_aligned_8bits(ptr, lane, f0, f1);
    else if constexpr (bits == 6) dq8_aligned_6bits(ptr, lane, f0, f1);
    else if constexpr (bits == 4) dq8_aligned_4bits(ptr, lane * 8, f0, f1);
    else if constexpr (bits == 2) dq8_aligned_2bits(ptr, lane * 8, f0, f1);
    else if constexpr (bits == 3) dq8<3, 4>(ptr, lane * 8, f0, f1);
    else if constexpr (bits == 7) { dq2x2<7>(ptr, lane * 8, f0); dq2x2<7>(ptr, lane * 8 + 4, f1); }
    else if constexpr (bits >= 10) dq8_frac<bits / 10>(ptr, lane * 8, f0, f1);
    else { dq4<bits>(ptr, lane * 8, f0); dq4<bits>(ptr, lane * 8 + 4, f1); }
}

__device__ __forceinline__ uint16_t h2_to_e4m3x2(uint32_t h2_bits, __half2 scale) {
    __half2 h = *reinterpret_cast<const __half2*>(&h2_bits);
    __half2 s = __hmul2(h, scale);
    __half2_raw raw = static_cast<__half2_raw>(s);
    return static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(raw, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t fragb_to_e4m3x4(const FragB& f, __half2 sc128) {
    const uint16_t lo = h2_to_e4m3x2(f.r[0], sc128);
    const uint16_t hi = h2_to_e4m3x2(f.r[1], sc128);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ void wht128(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        float p0 = __shfl_xor_sync(0xffffffffu, v0, i);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, i);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, i);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, i);
        if (lane & i) { v0 = p0 - v0; v1 = p1 - v1; v2 = p2 - v2; v3 = p3 - v3; }
        else          { v0 = v0 + p0; v1 = v1 + p1; v2 = v2 + p2; v3 = v3 + p3; }
    }
}

__device__ __forceinline__ void mma_fp16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Helper: finalize 8-warp block amax -> row_scale and quantize sh_xh[0..Kin) fp16 -> dst[0..Kin) fp8
__device__ __forceinline__ void finalize_block_quant_fp8(
        float tmax, float* sh_wmax, const __half* sh_xh, uint8_t* dst, float* rsc_out,
        int Kin, int warp, int lane) {
    const int nblks = Kin >> 7;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
    }
    if (lane == 0) sh_wmax[warp] = tmax;
    __syncthreads();
    if (warp == 0) {
        float bmax = lane < 8 ? sh_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, off));
        }
        if (lane == 0) {
            const float sc = fmaxf(bmax, 1e-6f) / 448.0f;
            sh_wmax[0] = 1.0f / sc;
            *rsc_out = sc;
        }
    }
    __syncthreads();

    const float inv_sc = sh_wmax[0];
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 hr = *reinterpret_cast<const uint2*>(sh_xh + k);
        const __half2 h01 = *reinterpret_cast<const __half2*>(&hr.x);
        const __half2 h23 = *reinterpret_cast<const __half2*>(&hr.y);
        float2 f01 = make_float2(__low2float(h01) * inv_sc, __high2float(h01) * inv_sc);
        float2 f23 = make_float2(__low2float(h23) * inv_sc, __high2float(h23) * inv_sc);
        uint16_t p01 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f01, __NV_SATFINITE, __NV_E4M3));
        uint16_t p23 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f23, __NV_SATFINITE, __NV_E4M3));
        *reinterpret_cast<uint32_t*>(dst + k) = (uint32_t)p01 | ((uint32_t)p23 << 16);
    }
}

// ===============================================================================================
// 1. Dense EXL3 Direct mul1 -> FP8 E4M3 Slab Reconstruction
// ===============================================================================================
template <int KB>
__global__ void __launch_bounds__(256) hy4_recon_fp8_col_kernel(
        const uint32_t* __restrict__ T, int ldt,
        uint8_t* __restrict__ WI8, int Kin, int nt_off) {
    constexpr int TW = tile_u32(KB);
    __shared__ uint32_t s_trellis[8][TW];
    __shared__ uint8_t s_tile[8][16][16];  // [warp][col_n][row_k]

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int kt = blockIdx.y;
    const int nt_local = blockIdx.x * 8 + warp;
    const int nt_global = nt_off + nt_local;
    const uint32_t* src = T + ((size_t)kt * ldt + nt_global) * TW;
    for (int i = lane; i < TW; i += 32) s_trellis[warp][i] = src[i];
    __syncwarp();

    FragB f0, f1;
    if constexpr (KB == 35) {
        uint32_t p0, p1;
        dq35_prep(lane, p0, p1);
        dq8_frac35_fast(s_trellis[warp], p0, p1, f0, f1);
    } else if constexpr (KB == 5) {
        uint32_t p0, p1;
        dq5_prep(lane, p0, p1);
        dq8_5bits_fast(s_trellis[warp], p0, p1, f0, f1);
    } else {
        dq_tile_lane<KB>(s_trellis[warp], lane, f0, f1);
    }
    const __half2 sc128 = __half2half2(__ushort_as_half(0x5800));  // exact 128.0 in fp16
    const uint16_t p00 = h2_to_e4m3x2(f0.r[0], sc128);
    const uint16_t p01 = h2_to_e4m3x2(f0.r[1], sc128);
    const uint16_t p10 = h2_to_e4m3x2(f1.r[0], sc128);
    const uint16_t p11 = h2_to_e4m3x2(f1.r[1], sc128);

    const int a = lane & 3, col = lane >> 2;
    *reinterpret_cast<uint16_t*>(&s_tile[warp][col][2 * a])         = p00;
    *reinterpret_cast<uint16_t*>(&s_tile[warp][col][2 * a + 8])     = p01;
    *reinterpret_cast<uint16_t*>(&s_tile[warp][col + 8][2 * a])     = p10;
    *reinterpret_cast<uint16_t*>(&s_tile[warp][col + 8][2 * a + 8]) = p11;
    __syncwarp();

    if (lane < 16) {
        const size_t n_row = (size_t)nt_local * 16 + lane;
        const uint4 v = *reinterpret_cast<const uint4*>(&s_tile[warp][lane][0]);
        *reinterpret_cast<uint4*>(WI8 + n_row * Kin + kt * 16) = v;
    }
}

// ===============================================================================================
// 2. Dense EXL3 Fused Input Rotations -> FP8 E4M3 + Per-Row Scale
// ===============================================================================================
__global__ void __launch_bounds__(256) hy4_rot_in_fp8_kernel(
        const __nv_bfloat16* __restrict__ X, int ldx,
        const __half* __restrict__ SUH,
        uint8_t* __restrict__ XH8, float* __restrict__ ROW_SCALE,
        int M, int Kin) {
    extern __shared__ __half sh_xh[];
    __shared__ float sh_wmax[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m = blockIdx.x, g = blockIdx.y;
    const int nblks = Kin >> 7;
    const __half* suh = SUH + (size_t)g * Kin;

    float tmax = 0.0f;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 xr = *reinterpret_cast<const uint2*>(X + (size_t)m * ldx + k);
        const uint2 sr = *reinterpret_cast<const uint2*>(suh + k);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sr.y);
        float v0 = bf_lo(xr.x) * __low2float(s01);
        float v1 = bf_hi(xr.x) * __high2float(s01);
        float v2 = bf_lo(xr.y) * __low2float(s23);
        float v3 = bf_hi(xr.y) * __high2float(s23);
        wht128(v0, v1, v2, v3, lane);
        v0 *= RSQRT128; v1 *= RSQRT128; v2 *= RSQRT128; v3 *= RSQRT128;
        tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        __half2 o01 = __floats2half2_rn(v0, v1), o23 = __floats2half2_rn(v2, v3);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(sh_xh + k) = o;
    }
    finalize_block_quant_fp8(
        tmax, sh_wmax, sh_xh, XH8 + ((size_t)g * M + m) * Kin,
        ROW_SCALE + (size_t)g * M + m, Kin, warp, lane);
}

__global__ void __launch_bounds__(256) hy4_rot_in_multi_fp8_kernel(
        const __nv_bfloat16* __restrict__ X, int ldx,
        const __half* __restrict__ SUH0, const __half* __restrict__ SUH1, const __half* __restrict__ SUH2,
        uint8_t* __restrict__ XH0, float* __restrict__ RSC0,
        uint8_t* __restrict__ XH1, float* __restrict__ RSC1,
        uint8_t* __restrict__ XH2, float* __restrict__ RSC2,
        int M, int Kin) {
    extern __shared__ uint16_t smem_u16[];
    __nv_bfloat16* sh_x = reinterpret_cast<__nv_bfloat16*>(smem_u16);
    __half* sh_xh = reinterpret_cast<__half*>(smem_u16 + Kin);
    __shared__ float sh_wmax[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m = blockIdx.x;
    const int nblks = Kin >> 7;

    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        *reinterpret_cast<uint2*>(sh_x + k) = *reinterpret_cast<const uint2*>(X + (size_t)m * ldx + k);
    }
    __syncthreads();

    auto run_one = [&](const __half* suh, uint8_t* dst, float* rsc) {
        float tmax = 0.0f;
        for (int blk = warp; blk < nblks; blk += 8) {
            const int k = blk * 128 + 4 * lane;
            const uint2 xr = *reinterpret_cast<const uint2*>(sh_x + k);
            const uint2 sr = *reinterpret_cast<const uint2*>(suh + k);
            const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x);
            const __half2 s23 = *reinterpret_cast<const __half2*>(&sr.y);
            float v0 = bf_lo(xr.x) * __low2float(s01);
            float v1 = bf_hi(xr.x) * __high2float(s01);
            float v2 = bf_lo(xr.y) * __low2float(s23);
            float v3 = bf_hi(xr.y) * __high2float(s23);
            wht128(v0, v1, v2, v3, lane);
            v0 *= RSQRT128; v1 *= RSQRT128; v2 *= RSQRT128; v3 *= RSQRT128;
            tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            __half2 o01 = __floats2half2_rn(v0, v1), o23 = __floats2half2_rn(v2, v3);
            uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(sh_xh + k) = o;
        }
        finalize_block_quant_fp8(tmax, sh_wmax, sh_xh, dst + (size_t)m * Kin, rsc + m, Kin, warp, lane);
        __syncthreads();
    };

    run_one(SUH0, XH0, RSC0);
    run_one(SUH1, XH1, RSC1);
    if (SUH2 != nullptr) run_one(SUH2, XH2, RSC2);
}

__global__ void __launch_bounds__(256) hy4_mul_sigmoid_rot_in_fp8_kernel(
        const __nv_bfloat16* __restrict__ X, int ldx,
        const __nv_bfloat16* __restrict__ G, int ldg,
        const __half* __restrict__ SUH,
        uint8_t* __restrict__ XH8, float* __restrict__ ROW_SCALE,
        int M, int Kin) {
    extern __shared__ __half sh_xh[];
    __shared__ float sh_wmax[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m = blockIdx.x;
    const int nblks = Kin >> 7;

    float tmax = 0.0f;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 xr = *reinterpret_cast<const uint2*>(X + (size_t)m * ldx + k);
        const uint2 gr = *reinterpret_cast<const uint2*>(G + (size_t)m * ldg + k);
        const uint2 sr = *reinterpret_cast<const uint2*>(SUH + k);
        float xv[4] = {bf_lo(xr.x), bf_hi(xr.x), bf_lo(xr.y), bf_hi(xr.y)};
        float gv[4] = {bf_lo(gr.x), bf_hi(gr.x), bf_lo(gr.y), bf_hi(gr.y)};
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float sg = bfr(__fdiv_rn(1.0f, 1.0f + ::expf(-gv[e])));
            v[e] = bfr(xv[e] * sg);
        }
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sr.y);
        float v0 = v[0] * __low2float(s01), v1 = v[1] * __high2float(s01);
        float v2 = v[2] * __low2float(s23), v3 = v[3] * __high2float(s23);
        wht128(v0, v1, v2, v3, lane);
        v0 *= RSQRT128; v1 *= RSQRT128; v2 *= RSQRT128; v3 *= RSQRT128;
        tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        __half2 o01 = __floats2half2_rn(v0, v1), o23 = __floats2half2_rn(v2, v3);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(sh_xh + k) = o;
    }
    finalize_block_quant_fp8(tmax, sh_wmax, sh_xh, XH8 + (size_t)m * Kin, ROW_SCALE + m, Kin, warp, lane);
}

__global__ void __launch_bounds__(256) hy4_silu_mul_rot_in_fp8_kernel(
        const __nv_bfloat16* __restrict__ G, int ldg,
        const __nv_bfloat16* __restrict__ U, int ldu,
        const __half* __restrict__ SUH,
        uint8_t* __restrict__ XH8, float* __restrict__ ROW_SCALE,
        int M, int Kin) {
    extern __shared__ __half sh_xh[];
    __shared__ float sh_wmax[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m = blockIdx.x;
    const int nblks = Kin >> 7;

    float tmax = 0.0f;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const uint2 gr = *reinterpret_cast<const uint2*>(G + (size_t)m * ldg + k);
        const uint2 ur = *reinterpret_cast<const uint2*>(U + (size_t)m * ldu + k);
        const uint2 sr = *reinterpret_cast<const uint2*>(SUH + k);
        float gv[4] = {bf_lo(gr.x), bf_hi(gr.x), bf_lo(gr.y), bf_hi(gr.y)};
        float uv[4] = {bf_lo(ur.x), bf_hi(ur.x), bf_lo(ur.y), bf_hi(ur.y)};
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float sl = bfr(__fdiv_rn(gv[e], 1.0f + ::expf(-gv[e])));
            v[e] = bfr(sl * uv[e]);
        }
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sr.y);
        float v0 = v[0] * __low2float(s01), v1 = v[1] * __high2float(s01);
        float v2 = v[2] * __low2float(s23), v3 = v[3] * __high2float(s23);
        wht128(v0, v1, v2, v3, lane);
        v0 *= RSQRT128; v1 *= RSQRT128; v2 *= RSQRT128; v3 *= RSQRT128;
        tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        __half2 o01 = __floats2half2_rn(v0, v1), o23 = __floats2half2_rn(v2, v3);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(sh_xh + k) = o;
    }
    finalize_block_quant_fp8(tmax, sh_wmax, sh_xh, XH8 + (size_t)m * Kin, ROW_SCALE + m, Kin, warp, lane);
}

__global__ void __launch_bounds__(256) hy4_combine_rot_prefill_fp8_kernel(
        const float* __restrict__ YD, const int* __restrict__ IDS, const float* __restrict__ WTS, int S,
        const __half* __restrict__ SUH,
        uint8_t* __restrict__ XH8, float* __restrict__ ROW_SCALE,
        int M, int Kin) {
    extern __shared__ __half sh_xh[];
    __shared__ int ord[64];
    __shared__ float sh_wmax[8];
    const int m = blockIdx.x;
    if (threadIdx.x < S) {
        const int e = IDS[m * S + threadIdx.x];
        int r = 0;
        for (int s = 0; s < S; ++s) r += IDS[m * S + s] < e || (IDS[m * S + s] == e && s < (int)threadIdx.x);
        ord[r] = threadIdx.x;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nblks = Kin >> 7;
    float tmax = 0.0f;
    for (int blk = warp; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int r = 0; r < S; ++r) {
            const int s = ord[r];
            const float w = WTS[m * S + s];
            const float4 y4 = *reinterpret_cast<const float4*>(YD + (size_t)(m * S + s) * Kin + k);
            a0 = fmaf(w, y4.x, a0); a1 = fmaf(w, y4.y, a1);
            a2 = fmaf(w, y4.z, a2); a3 = fmaf(w, y4.w, a3);
        }
        const uint2 sr = *reinterpret_cast<const uint2*>(SUH + k);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sr.y);
        float v0 = bfr(a0) * __low2float(s01), v1 = bfr(a1) * __high2float(s01);
        float v2 = bfr(a2) * __low2float(s23), v3 = bfr(a3) * __high2float(s23);
        wht128(v0, v1, v2, v3, lane);
        v0 *= RSQRT128; v1 *= RSQRT128; v2 *= RSQRT128; v3 *= RSQRT128;
        tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        __half2 o01 = __floats2half2_rn(v0, v1), o23 = __floats2half2_rn(v2, v3);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(sh_xh + k) = o;
    }
    finalize_block_quant_fp8(tmax, sh_wmax, sh_xh, XH8 + (size_t)m * Kin, ROW_SCALE + m, Kin, warp, lane);
}

// ===============================================================================================
// 3. Dense EXL3 Output WHT128 + Per-Row Rescale + SVH -> BF16
// ===============================================================================================
__global__ void __launch_bounds__(128) hy4_rot_out_bf16_kernel(
        const __nv_bfloat16* __restrict__ YP, int ldp,
        const float* __restrict__ ROW_SCALE,
        const __half* __restrict__ SVH,
        __nv_bfloat16* __restrict__ Y, int ldy, int M, int N) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blk = blockIdx.x * 4 + warp;
    if (blk * 128 >= N) return;
    const int m = blockIdx.y;
    const int n = blk * 128 + 4 * lane;
    const float sc = ROW_SCALE[m] * RSQRT128;
    const uint2 yr = *reinterpret_cast<const uint2*>(YP + (size_t)m * ldp + n);
    float v0 = bf_lo(yr.x), v1 = bf_hi(yr.x), v2 = bf_lo(yr.y), v3 = bf_hi(yr.y);
    wht128(v0, v1, v2, v3, lane);
    const uint2 sv = *reinterpret_cast<const uint2*>(SVH + n);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
    v0 = v0 * sc * __low2float(s01);  v1 = v1 * sc * __high2float(s01);
    v2 = v2 * sc * __low2float(s23);  v3 = v3 * sc * __high2float(s23);
    __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1), o23 = __floats2bfloat162_rn(v2, v3);
    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(Y + (size_t)m * ldy + n) = o;
}

// ===============================================================================================
// 4. Hybrid FP8 Routed MoE Prefill (2x4-warp BM=64/128, 2 CTAs/SM, 0 spills)
// ===============================================================================================
struct MoEArgsFP8 {
    const uint32_t* const* tr;
    const int* kb;
    const __half* const* su;
    const __half* const* sv;
};

static inline MoEArgsFP8 moe_args_fp8(const torch::Tensor& tr, const torch::Tensor& kb,
                                      const torch::Tensor& su, const torch::Tensor& sv) {
    return {reinterpret_cast<const uint32_t* const*>(tr.data_ptr()),
            reinterpret_cast<const int*>(kb.data_ptr()),
            reinterpret_cast<const __half* const*>(su.data_ptr()),
            reinterpret_cast<const __half* const*>(sv.data_ptr())};
}

__global__ void __launch_bounds__(1024) hy4_plan_iend128_kernel(
        const int* __restrict__ CNT, int G, int* __restrict__ IEND128) {
    __shared__ int ws[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int v = (tid < G) ? ((CNT[tid] + 127) >> 7) : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += y;
    }
    if (lane == 31) ws[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int w = ws[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        ws[lane] = w;
    }
    __syncthreads();
    const int base = warp > 0 ? ws[warp - 1] : 0;
    if (tid < G) IEND128[tid] = base + v;
}

__global__ void __launch_bounds__(256) hy4_pair_rot_fp8_kernel(
        const __nv_bfloat16* __restrict__ X, int ldx, int S,
        const int* __restrict__ CNT, const int* __restrict__ PSTART, const int* __restrict__ IEND16,
        const int* __restrict__ DST, int G, MoEArgsFP8 a,
        uint8_t* __restrict__ XH8, float* __restrict__ ROW_SCALE, int R, int Kin) {
    extern __shared__ uint8_t smem_raw[];
    __half* sh_half = reinterpret_cast<__half*>(smem_raw);            // [8][Kin]
    uint8_t* sh_fp8 = smem_raw + (size_t)8 * Kin * sizeof(__half);    // [16][Kin]

    const int t16 = (int)blockIdx.x;
    if (t16 >= IEND16[G - 1]) return;
    int lo = 0, hi = G - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (IEND16[mid] > t16) hi = mid; else lo = mid + 1;
    }
    const int gi = lo;
    const int ti = t16 - (gi ? IEND16[gi - 1] : 0);
    const int r0 = PSTART[gi] + ti * 16;
    const int nr = min(16, CNT[gi] - ti * 16);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nblks = Kin >> 7;
    const int KT32 = Kin >> 5;
    const int rt = r0 >> 4;
    const int g = lane >> 2, t = lane & 3;
    __half* my_half = sh_half + (size_t)warp * Kin;

    auto do_phase = [&](int phase) {
        const __half* suh = a.su[gi * 3 + phase];
        float* rsc_dst = ROW_SCALE + (size_t)phase * R;
        for (int pass = 0; pass < 2; ++pass) {
            const int rr = pass * 8 + warp;
            uint8_t* row_fp8 = sh_fp8 + (size_t)rr * Kin;
            if (rr < nr) {
                const int m = DST[r0 + rr] / S;
                const __nv_bfloat16* xrow = X + (size_t)m * ldx;
                float tmax = 0.0f;
                for (int blk = 0; blk < nblks; ++blk) {
                    const int k = blk * 128 + 4 * lane;
                    const uint2 xr = *reinterpret_cast<const uint2*>(xrow + k);
                    const uint2 sr = *reinterpret_cast<const uint2*>(suh + k);
                    const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x);
                    const __half2 s23 = *reinterpret_cast<const __half2*>(&sr.y);
                    float v0 = bf_lo(xr.x) * __low2float(s01);
                    float v1 = bf_hi(xr.x) * __high2float(s01);
                    float v2 = bf_lo(xr.y) * __low2float(s23);
                    float v3 = bf_hi(xr.y) * __high2float(s23);
                    wht128(v0, v1, v2, v3, lane);
                    v0 *= RSQRT128; v1 *= RSQRT128; v2 *= RSQRT128; v3 *= RSQRT128;
                    tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                    __half2 o01 = __floats2half2_rn(v0, v1), o23 = __floats2half2_rn(v2, v3);
                    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
                    *reinterpret_cast<uint2*>(my_half + k) = o;
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
                }
                const float sc = fmaxf(tmax, 1e-6f) / 448.0f;
                const float inv_sc = 1.0f / sc;
                if (lane == 0) rsc_dst[r0 + rr] = sc;
                for (int blk = 0; blk < nblks; ++blk) {
                    const int k = blk * 128 + 4 * lane;
                    const uint2 hr = *reinterpret_cast<const uint2*>(my_half + k);
                    const __half2 h01 = *reinterpret_cast<const __half2*>(&hr.x);
                    const __half2 h23 = *reinterpret_cast<const __half2*>(&hr.y);
                    float2 f01 = make_float2(__low2float(h01) * inv_sc, __high2float(h01) * inv_sc);
                    float2 f23 = make_float2(__low2float(h23) * inv_sc, __high2float(h23) * inv_sc);
                    uint16_t p01 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f01, __NV_SATFINITE, __NV_E4M3));
                    uint16_t p23 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f23, __NV_SATFINITE, __NV_E4M3));
                    *reinterpret_cast<uint32_t*>(row_fp8 + k) = (uint32_t)p01 | ((uint32_t)p23 << 16);
                }
            } else {
                if (lane == 0) rsc_dst[r0 + rr] = 0.0f;
                for (int blk = 0; blk < nblks; ++blk) {
                    *reinterpret_cast<uint32_t*>(row_fp8 + blk * 128 + 4 * lane) = 0u;
                }
            }
        }
        __syncthreads();

        uint4* xh_dst = reinterpret_cast<uint4*>(XH8 + (size_t)phase * R * Kin);
        auto pack4 = [&](int row, int base) -> uint32_t {
            const uint16_t lo2 = *reinterpret_cast<const uint16_t*>(sh_fp8 + (size_t)row * Kin + base);
            const uint16_t hi2 = *reinterpret_cast<const uint16_t*>(sh_fp8 + (size_t)row * Kin + base + 8);
            return (uint32_t)lo2 | ((uint32_t)hi2 << 16);
        };
        for (int kt32 = warp; kt32 < KT32; kt32 += 8) {
            const int base0 = kt32 * 32 + 2 * t;
            const int base1 = base0 + 16;
            const size_t off = ((size_t)rt * KT32 + kt32) * 32 + lane;
            xh_dst[off] = make_uint4(
                pack4(g, base0), pack4(g + 8, base0),
                pack4(g, base1), pack4(g + 8, base1));
        }
        if (phase == 0) __syncthreads();
    };

    do_phase(0);
    do_phase(1);
}

constexpr int HP8_RP = 132, HP8_GSH_U32 = 68;
constexpr int HP8_RED_BYTES = 16 * HP8_RP * 4;  // 8,448 B (>= max shared trellis stage 6,144 B)

// 2x4-warp (WM=2, WN=4, WK=1) shared-trellis FP8 m16n8k32.e4m3 GEMM accumulator.
// Accumulators per thread: MT_W=2 (BM=64) -> 32 floats; MT_W=4 (BM=128) -> 64 floats -> <=128 regs = 2 CTAs/SM!
template <int KB, int MT_W>
__device__ __forceinline__ void hy4_gemm_fp8_2x4(
        const uint8_t* __restrict__ xh8, int Kin, const uint32_t* __restrict__ T, int ldt,
        int cb, int nr, float acc[MT_W][2][2][4], uint32_t* stage) {
    constexpr int TW = tile_u32(KB), ST = 3;
    constexpr int SW_HALF = 8 * TW;        // 8 N-tiles: 224 u32 (56 uint4) for kb=35; 256 u32 (64 uint4) for kb=4
    constexpr int SW = 2 * SW_HALF;        // 2 K-halves: 448 u32 (1,792 B) for kb=35; 512 u32 (2,048 B) for kb=4
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2;
    const int kh = tid >> 7, t128 = tid & 127;
    const int KT32 = Kin >> 5;
    const int nt0 = cb * 8;
    const int row_base = wm * (16 * MT_W);
    const __half2 sc128 = __half2half2(__ushort_as_half(0x5800));
    uint32_t dq35_p0 = 0u, dq35_p1 = 0u;
    if constexpr (KB == 35) dq35_prep(lane, dq35_p0, dq35_p1);

#pragma unroll
    for (int a = 0; a < MT_W; ++a)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[a][j][h][c] = 0.f;

    uint32_t mask_bits = 0u;
#pragma unroll
    for (int a = 0; a < MT_W; ++a) {
        if (row_base + 16 * a + g < nr)     mask_bits |= (1u << (2 * a));
        if (row_base + 16 * a + 8 + g < nr) mask_bits |= (1u << (2 * a + 1));
    }

    auto issue = [&](int kt32, int buf) {
        if (kt32 < KT32 && t128 < SW_HALF / 4) {
            const int kt = kt32 * 2 + kh;
            const uint4* src = reinterpret_cast<const uint4*>(T + ((size_t)kt * ldt + nt0) * TW);
            uint4* dst = reinterpret_cast<uint4*>(stage + buf * SW + kh * SW_HALF);
            cp_async16(dst + t128, src + t128);
        }
        cp_commit();
    };

    const uint4* xf = reinterpret_cast<const uint4*>(xh8 + (size_t)row_base * Kin);

#pragma unroll
    for (int s = 0; s < ST - 1; ++s) issue(s, s);

    for (int kt32 = 0; kt32 < KT32; ++kt32) {
        uint4 xa[MT_W];
#pragma unroll
        for (int a = 0; a < MT_W; ++a) {
            uint4 v = (row_base + 16 * a < nr) ? xf[((size_t)a * KT32 + kt32) * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
            const bool lo = (mask_bits >> (2 * a)) & 1u;
            const bool hi = (mask_bits >> (2 * a + 1)) & 1u;
            if (!lo) { v.x = 0u; v.z = 0u; }
            if (!hi) { v.y = 0u; v.w = 0u; }
            xa[a] = v;
        }
        issue(kt32 + ST - 1, (kt32 + ST - 1) % ST);
        cp_wait<ST - 1>();
        __syncthreads();
        const uint32_t* buf0 = stage + (kt32 % ST) * SW + (wn * 2) * TW;
        const uint32_t* buf1 = buf0 + SW_HALF;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            FragB f0, f1;
            if constexpr (KB == 35) dq8_frac35_fast(buf0 + j * TW, dq35_p0, dq35_p1, f0, f1);
            else                    dq8_aligned_4bits(buf0 + j * TW, lane * 8, f0, f1);
            const uint32_t b0_lo = fragb_to_e4m3x4(f0, sc128);
            const uint32_t b1_lo = fragb_to_e4m3x4(f1, sc128);
            if constexpr (KB == 35) dq8_frac35_fast(buf1 + j * TW, dq35_p0, dq35_p1, f0, f1);
            else                    dq8_aligned_4bits(buf1 + j * TW, lane * 8, f0, f1);
            const uint32_t b0_hi = fragb_to_e4m3x4(f0, sc128);
            const uint32_t b1_hi = fragb_to_e4m3x4(f1, sc128);
#pragma unroll
            for (int a = 0; a < MT_W; ++a) {
                mma_fp8(acc[a][j][0], xa[a].x, xa[a].y, xa[a].z, xa[a].w, b0_lo, b0_hi);
                mma_fp8(acc[a][j][1], xa[a].x, xa[a].y, xa[a].z, xa[a].w, b1_lo, b1_hi);
            }
        }
        __syncthreads();
    }
    cp_wait<0>();
    __syncthreads();
}

// 2x4-warp fused FP8 Gate+Up+SwiGLU -> exact FP16 XD kernel (BM=64 -> MT_W=2, BM=128 -> MT_W=4; 2 CTAs/SM!).
template <int KB, int BM>
__global__ void __launch_bounds__(256, 2) hy4_prefill_gud_fp8_2x4_kernel(
        const uint8_t* __restrict__ XH8, const float* __restrict__ ROW_SCALE,
        int R, int H, int I,
        const int* __restrict__ CNT, const int* __restrict__ PSTART, const int* __restrict__ IEND, int G,
        MoEArgsFP8 a, __half* __restrict__ XD, float clim) {
    constexpr int MT_W = BM / 32;  // 2 for BM=64, 4 for BM=128
    extern __shared__ uint32_t smem[];
    const int ncb = I / 128;
    const int item = (int)blockIdx.x / ncb, cb = (int)blockIdx.x % ncb;
    if (item >= IEND[G - 1]) return;
    int lo = 0, hi = G - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (IEND[mid] > item) hi = mid; else lo = mid + 1;
    }
    const int gi = lo;
    const int ji = item - (gi ? IEND[gi - 1] : 0);
    const int r0 = PSTART[gi] + ji * BM;
    const int nr = min(BM, CNT[gi] - ji * BM);
    const int nr_tiles = (nr + 15) >> 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2, t = lane & 3;
    const int ldt = I / 16;
    const int n = cb * 128 + 4 * lane;

    float* red = reinterpret_cast<float*>(smem);                         // [16][132] = 8,448 B (overlays stage)
    uint32_t* gsh32 = smem + (HP8_RED_BYTES / 4);                        // [BM][68] u32

    float acc[MT_W][2][2][4];
    auto dump_acc_tile = [&](int at) {
        auto write_tile = [&](const float t_acc[2][2][4]) {
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = (wn * 2 + j) * 16 + h * 8 + 2 * t;
                    red[g * HP8_RP + col]           = t_acc[j][h][0];
                    red[g * HP8_RP + col + 1]       = t_acc[j][h][1];
                    red[(g + 8) * HP8_RP + col]     = t_acc[j][h][2];
                    red[(g + 8) * HP8_RP + col + 1] = t_acc[j][h][3];
                }
        };
        if (at == 0)      write_tile(acc[0]);
        else if (at == 1) write_tile(acc[1]);
        else if constexpr (MT_W > 2) {
            if (at == 2)  write_tile(acc[2]);
            else          write_tile(acc[3]);
        }
    };

    // 1. Gate pass -> BF16 in gsh32 (16 rows per wave)
    hy4_gemm_fp8_2x4<KB, MT_W>(XH8 + (size_t)r0 * H, H, a.tr[gi * 3 + 0], ldt, cb, nr, acc, smem);
    {
        const uint2 sv = *reinterpret_cast<const uint2*>(a.sv[gi * 3 + 0] + n);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
        for (int w_m = 0; w_m < 2; ++w_m) {
            for (int at = 0; at < MT_W; ++at) {
                const int m0 = (w_m * MT_W + at) * 16;
                if (m0 >= nr) continue;
                if (wm == w_m) dump_acc_tile(at);
                __syncthreads();
                for (int rm = warp; rm < 16; rm += 8) {
                    const int m = m0 + rm;
                    if (m < nr) {
                        const float sc = ROW_SCALE[r0 + m] * RSQRT128_INV128;
                        const float* rr = red + rm * HP8_RP + 4 * lane;
                        float v0 = rr[0], v1 = rr[1], v2 = rr[2], v3 = rr[3];
                        wht128(v0, v1, v2, v3, lane);
                        v0 = v0 * sc * __low2float(s01);  v1 = v1 * sc * __high2float(s01);
                        v2 = v2 * sc * __low2float(s23);  v3 = v3 * sc * __high2float(s23);
                        __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1), o23 = __floats2bfloat162_rn(v2, v3);
                        gsh32[m * HP8_GSH_U32 + 2 * lane]     = *reinterpret_cast<uint32_t*>(&o01);
                        gsh32[m * HP8_GSH_U32 + 2 * lane + 1] = *reinterpret_cast<uint32_t*>(&o23);
                    }
                }
                __syncthreads();
            }
        }
    }

    // 2. Up pass -> exact BF16 clamp + SiLU + down-stage WHT -> exact FP16 in gsh32 -> coalesced XD store
    hy4_gemm_fp8_2x4<KB, MT_W>(XH8 + ((size_t)R + r0) * H, H, a.tr[gi * 3 + 1], ldt, cb, nr, acc, smem);
    {
        const uint2 sv = *reinterpret_cast<const uint2*>(a.sv[gi * 3 + 1] + n);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
        const uint2 sr = *reinterpret_cast<const uint2*>(a.su[gi * 3 + 2] + n);
        const __half2 d01 = *reinterpret_cast<const __half2*>(&sr.x), d23 = *reinterpret_cast<const __half2*>(&sr.y);
        for (int w_m = 0; w_m < 2; ++w_m) {
            for (int at = 0; at < MT_W; ++at) {
                const int m0 = (w_m * MT_W + at) * 16;
                if (m0 >= nr) continue;
                if (wm == w_m) dump_acc_tile(at);
                __syncthreads();
                for (int rm = warp; rm < 16; rm += 8) {
                    const int m = m0 + rm;
                    if (m < nr) {
                        const float sc = ROW_SCALE[(size_t)R + r0 + m] * RSQRT128_INV128;
                        const float* rr = red + rm * HP8_RP + 4 * lane;
                        float u0 = rr[0], u1 = rr[1], u2 = rr[2], u3 = rr[3];
                        wht128(u0, u1, u2, u3, lane);
                        u0 = u0 * sc * __low2float(s01);  u1 = u1 * sc * __high2float(s01);
                        u2 = u2 * sc * __low2float(s23);  u3 = u3 * sc * __high2float(s23);
                        __nv_bfloat162 o01 = __floats2bfloat162_rn(u0, u1), o23 = __floats2bfloat162_rn(u2, u3);
                        const uint32_t gx = gsh32[m * HP8_GSH_U32 + 2 * lane];
                        const uint32_t gy = gsh32[m * HP8_GSH_U32 + 2 * lane + 1];
                        const uint32_t ux = *reinterpret_cast<uint32_t*>(&o01);
                        const uint32_t uy = *reinterpret_cast<uint32_t*>(&o23);
                        float gv[4] = {bf_lo(gx), bf_hi(gx), bf_lo(gy), bf_hi(gy)};
                        float uv[4] = {bf_lo(ux), bf_hi(ux), bf_lo(uy), bf_hi(uy)};
                        float v[4];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            if (clim > 0.0f) {
                                if (gv[q] > clim) gv[q] = clim;
                                if (uv[q] > clim) uv[q] = clim;
                                else if (uv[q] < -clim) uv[q] = -clim;
                            }
                            v[q] = bfr(bfr(gv[q] / (1.0f + ::expf(-gv[q]))) * uv[q]);
                        }
                        float w0 = v[0] * __low2float(d01), w1 = v[1] * __high2float(d01);
                        float w2 = v[2] * __low2float(d23), w3 = v[3] * __high2float(d23);
                        wht128(w0, w1, w2, w3, lane);
                        __half2 h01 = __floats2half2_rn(w0 * RSQRT128, w1 * RSQRT128);
                        __half2 h23 = __floats2half2_rn(w2 * RSQRT128, w3 * RSQRT128);
                        gsh32[m * HP8_GSH_U32 + 2 * lane]     = *reinterpret_cast<uint32_t*>(&h01);
                        gsh32[m * HP8_GSH_U32 + 2 * lane + 1] = *reinterpret_cast<uint32_t*>(&h23);
                    } else {
                        gsh32[m * HP8_GSH_U32 + 2 * lane]     = 0u;
                        gsh32[m * HP8_GSH_U32 + 2 * lane + 1] = 0u;
                    }
                }
                __syncthreads();
            }
        }
    }

    const int KT_d = I / 16;
    const int rt0 = r0 >> 4;
    uint4* xd4 = reinterpret_cast<uint4*>(XD);
    for (int tk = warp; tk < nr_tiles * 8; tk += 8) {
        const int aa = tk >> 3, kt_sub = tk & 7;
        const int c0 = kt_sub * 8 + t;
        const int row_lo = aa * 16 + g, row_hi = row_lo + 8;
        const size_t off = (((size_t)(rt0 + aa) * KT_d + (size_t)cb * 8 + kt_sub) * 32) + lane;
        xd4[off] = make_uint4(
            gsh32[row_lo * HP8_GSH_U32 + c0], gsh32[row_hi * HP8_GSH_U32 + c0],
            gsh32[row_lo * HP8_GSH_U32 + c0 + 4], gsh32[row_hi * HP8_GSH_U32 + c0 + 4]);
    }
}

// 2x4-warp (WM=2, WN=4, WK=1) exact-FP16 Down GEMM (KB in {35, 4, 5}, BM in {64, 128}, 2 CTAs/SM, 8.25 KiB SMEM!).
template <int KB, int BM>
__global__ void __launch_bounds__(256, 2) hy4_prefill_down_fp16_2x4_kernel(
        const __half* __restrict__ XD, int R, int I, int H,
        const int* __restrict__ CNT, const int* __restrict__ PSTART, const int* __restrict__ IEND,
        const int* __restrict__ DST, int G, MoEArgsFP8 a, float* __restrict__ YD) {
    constexpr int MT_W = BM / 32;  // 2 for BM=64, 4 for BM=128
    constexpr int TW = tile_u32(KB), ST = 3;
    constexpr int SW = 8 * TW;     // 8 N-tiles: 224/256/320 u32 = 56/64/80 uint4
    extern __shared__ uint32_t smem[];
    const int ncb = H / 128;
    const int item = (int)blockIdx.x / ncb, cb = (int)blockIdx.x % ncb;
    if (item >= IEND[G - 1]) return;
    int lo = 0, hi = G - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (IEND[mid] > item) hi = mid; else lo = mid + 1;
    }
    const int gi = lo;
    const int ji = item - (gi ? IEND[gi - 1] : 0);
    const int r0 = PSTART[gi] + ji * BM;
    const int nr = min(BM, CNT[gi] - ji * BM);
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2, t = lane & 3;
    const int KT = I / 16;
    const int ldt = H / 16;
    const int nt0 = cb * 8;
    const int row_base = wm * (16 * MT_W);
    const uint32_t* T = a.tr[gi * 3 + 2];

    uint32_t dq_p0 = 0u, dq_p1 = 0u;
    if constexpr (KB == 35) dq35_prep(lane, dq_p0, dq_p1);
    else if constexpr (KB == 5) dq5_prep(lane, dq_p0, dq_p1);

    float acc[MT_W][2][2][4];
#pragma unroll
    for (int aa = 0; aa < MT_W; ++aa)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[aa][j][h][c] = 0.f;

    uint32_t mask_bits = 0u;
#pragma unroll
    for (int aa = 0; aa < MT_W; ++aa) {
        if (row_base + 16 * aa + g < nr)     mask_bits |= (1u << (2 * aa));
        if (row_base + 16 * aa + 8 + g < nr) mask_bits |= (1u << (2 * aa + 1));
    }

    auto issue = [&](int kt, int buf) {
        if (kt < KT && tid < SW / 4) {
            const uint4* src = reinterpret_cast<const uint4*>(T + ((size_t)kt * ldt + nt0) * TW);
            uint4* dst = reinterpret_cast<uint4*>(smem + buf * SW);
            cp_async16(dst + tid, src + tid);
        }
        cp_commit();
    };

    const uint4* xf = reinterpret_cast<const uint4*>(XD + (size_t)(r0 + row_base) * I);
    uint4 n1[MT_W];
    auto load_x = [&](int kt, uint4* dst) {
#pragma unroll
        for (int aa = 0; aa < MT_W; ++aa)
            dst[aa] = (row_base + 16 * aa < nr) ? xf[((size_t)aa * KT + kt) * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
    };

#pragma unroll
    for (int s = 0; s < ST - 1; ++s) issue(s, s);
    if (KT > 0) load_x(0, n1);

    for (int kt = 0; kt < KT; ++kt) {
        uint32_t xa[MT_W][4];
#pragma unroll
        for (int aa = 0; aa < MT_W; ++aa) {
            const uint4 v = n1[aa];
            const bool lo_r = (mask_bits >> (2 * aa)) & 1u;
            const bool hi_r = (mask_bits >> (2 * aa + 1)) & 1u;
            xa[aa][0] = lo_r ? v.x : 0u; xa[aa][1] = hi_r ? v.y : 0u;
            xa[aa][2] = lo_r ? v.z : 0u; xa[aa][3] = hi_r ? v.w : 0u;
        }
        if (kt + 1 < KT) load_x(kt + 1, n1);
        issue(kt + ST - 1, (kt + ST - 1) % ST);
        cp_wait<ST - 1>();
        __syncthreads();
        const uint32_t* buf = smem + (kt % ST) * SW + (wn * 2) * TW;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            FragB f0, f1;
            if constexpr (KB == 35) dq8_frac35_fast(buf + j * TW, dq_p0, dq_p1, f0, f1);
            else if constexpr (KB == 4) dq8_aligned_4bits(buf + j * TW, lane * 8, f0, f1);
            else dq8_5bits_fast(buf + j * TW, dq_p0, dq_p1, f0, f1);
#pragma unroll
            for (int aa = 0; aa < MT_W; ++aa) {
                mma_fp16(acc[aa][j][0], xa[aa][0], xa[aa][1], xa[aa][2], xa[aa][3], f0.r[0], f0.r[1]);
                mma_fp16(acc[aa][j][1], xa[aa][0], xa[aa][1], xa[aa][2], xa[aa][3], f1.r[0], f1.r[1]);
            }
        }
        __syncthreads();
    }
    cp_wait<0>();
    __syncthreads();

    float* red = reinterpret_cast<float*>(smem);
    const int n = cb * 128 + 4 * lane;
    const uint2 sv = *reinterpret_cast<const uint2*>(a.sv[gi * 3 + 2] + n);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
    for (int w_m = 0; w_m < 2; ++w_m) {
        for (int at = 0; at < MT_W; ++at) {
            const int m0 = (w_m * MT_W + at) * 16;
            if (m0 >= nr) continue;
            if (wm == w_m) {
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = (wn * 2 + j) * 16 + h * 8 + 2 * t;
                        red[g * HP8_RP + col]           = acc[at][j][h][0];
                        red[g * HP8_RP + col + 1]       = acc[at][j][h][1];
                        red[(g + 8) * HP8_RP + col]     = acc[at][j][h][2];
                        red[(g + 8) * HP8_RP + col + 1] = acc[at][j][h][3];
                    }
            }
            __syncthreads();
            for (int rm = warp; rm < 16; rm += 8) {
                const int m = m0 + rm;
                if (m < nr) {
                    const float* rr = red + rm * HP8_RP + 4 * lane;
                    float v0 = rr[0], v1 = rr[1], v2 = rr[2], v3 = rr[3];
                    wht128(v0, v1, v2, v3, lane);
                    v0 = v0 * RSQRT128 * __low2float(s01);  v1 = v1 * RSQRT128 * __high2float(s01);
                    v2 = v2 * RSQRT128 * __low2float(s23);  v3 = v3 * RSQRT128 * __high2float(s23);
                    const int dst_row = DST[r0 + m];
                    *reinterpret_cast<float4*>(YD + (size_t)dst_row * H + n) = make_float4(v0, v1, v2, v3);
                }
            }
            __syncthreads();
        }
    }
}

template <int KB, int BM>
static void launch_gud_fp8_2x4(
        const uint8_t* xh8, const float* row_scale, int R, int H, int I,
        const int* cnt, const int* pstart, const int* iend, int G, MoEArgsFP8 args,
        __half* xd, int64_t items, float clim, cudaStream_t st) {
    constexpr size_t gsh_bytes = (size_t)BM * HP8_GSH_U32 * 4;
    constexpr size_t smem = HP8_RED_BYTES + gsh_bytes;  // 25,856 B (BM=64) or 43,264 B (BM=128) -> 2 CTAs/SM!
    auto kern = hy4_prefill_gud_fp8_2x4_kernel<KB, BM>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr_set = true;
    }
    kern<<<dim3((int)(items * (I / 128))), dim3(256), smem, st>>>(
        xh8, row_scale, R, H, I, cnt, pstart, iend, G, args, xd, clim);
}

template <int KB, int BM>
static void launch_down_fp16_2x4(
        const __half* xd, int R, int I, int H,
        const int* cnt, const int* pstart, const int* iend, const int* dst,
        int G, MoEArgsFP8 args, float* yd, int64_t items, cudaStream_t st) {
    constexpr size_t smem = HP8_RED_BYTES;  // 8,448 B (>= max stage 3,840 B)
    hy4_prefill_down_fp16_2x4_kernel<KB, BM><<<dim3((int)(items * (H / 128))), dim3(256), smem, st>>>(
        xd, R, I, H, cnt, pstart, iend, dst, G, args, yd);
}

}  // namespace

// ===============================================================================================
// Host Entrypoints
// ===============================================================================================
void hy4_exl3_recon_fp8(torch::Tensor t, torch::Tensor wi8, int64_t kb, int64_t n0) {
    const at::cuda::OptionalCUDAGuard guard(t.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(t.dtype() == torch::kInt16 && t.dim() == 3 && t.stride(2) == 1 && t.stride(1) == t.size(2), "trellis");
    TORCH_CHECK(wi8.is_contiguous() && wi8.dim() == 2 && wi8.element_size() == 1, "wi8 [N_seg, Kin] fp8");
    const int Kin = (int)t.size(0) * 16;
    const int n_seg = (int)wi8.size(0);
    const int ldt = (int)(t.stride(0) / t.stride(1));
    TORCH_CHECK(wi8.size(1) == Kin && n_seg % 128 == 0 && n0 % 128 == 0, "recon_fp8 shapes");
    dim3 grid(n_seg / 128, Kin / 16);
    uint8_t* out = reinterpret_cast<uint8_t*>(wi8.data_ptr());
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(t.data_ptr());
    const int nt_off = (int)(n0 / 16);
    switch (kb) {
        case 2:  hy4_recon_fp8_col_kernel<2><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 3:  hy4_recon_fp8_col_kernel<3><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 4:  hy4_recon_fp8_col_kernel<4><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 5:  hy4_recon_fp8_col_kernel<5><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 6:  hy4_recon_fp8_col_kernel<6><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 7:  hy4_recon_fp8_col_kernel<7><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 8:  hy4_recon_fp8_col_kernel<8><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 15: hy4_recon_fp8_col_kernel<15><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 25: hy4_recon_fp8_col_kernel<25><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        case 35: hy4_recon_fp8_col_kernel<35><<<grid, 256, 0, st>>>(tp, ldt, out, Kin, nt_off); break;
        default: TORCH_CHECK(false, "hy4_exl3_recon_fp8: bad kb ", kb);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "hy4_exl3_recon_fp8 launch failed");
}

void hy4_exl3_rot_in_fp8(torch::Tensor x, torch::Tensor suh, torch::Tensor xh8, torch::Tensor row_scale) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0, "x bf16");
    const int M = (int)x.size(0), Kin = (int)x.size(1), G = (int)suh.size(0);
    TORCH_CHECK(Kin % 128 == 0 && suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.size(1) == Kin, "suh");
    TORCH_CHECK(xh8.is_contiguous() && xh8.element_size() == 1 && xh8.numel() == (int64_t)G * M * Kin, "xh8");
    TORCH_CHECK(row_scale.dtype() == torch::kFloat && row_scale.is_contiguous() && row_scale.numel() == (int64_t)G * M, "row_scale");
    if (M == 0) return;
    const size_t smem = (size_t)Kin * sizeof(__half);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(hy4_rot_in_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    hy4_rot_in_fp8_kernel<<<dim3(M, G), 256, smem, st>>>(
        (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0),
        (const __half*)suh.data_ptr(),
        reinterpret_cast<uint8_t*>(xh8.data_ptr()),
        (float*)row_scale.data_ptr(), M, Kin);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "hy4_exl3_rot_in_fp8 launch failed");
}

void hy4_exl3_rot_in_multi_fp8(
        torch::Tensor x,
        torch::Tensor suh0, torch::Tensor suh1, c10::optional<torch::Tensor> suh2,
        torch::Tensor xh8_0, torch::Tensor rsc0,
        torch::Tensor xh8_1, torch::Tensor rsc1,
        c10::optional<torch::Tensor> xh8_2, c10::optional<torch::Tensor> rsc2) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)x.size(0), Kin = (int)x.size(1);
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0 && Kin % 128 == 0, "x");
    TORCH_CHECK(suh0.dtype() == torch::kHalf && suh0.is_contiguous() && suh0.numel() == Kin, "suh0");
    TORCH_CHECK(suh1.dtype() == torch::kHalf && suh1.is_contiguous() && suh1.numel() == Kin, "suh1");
    TORCH_CHECK(xh8_0.is_contiguous() && xh8_0.element_size() == 1 && xh8_0.numel() == (int64_t)M * Kin, "xh8_0");
    TORCH_CHECK(xh8_1.is_contiguous() && xh8_1.element_size() == 1 && xh8_1.numel() == (int64_t)M * Kin, "xh8_1");
    TORCH_CHECK(rsc0.dtype() == torch::kFloat && rsc0.is_contiguous() && rsc0.numel() == M, "rsc0");
    TORCH_CHECK(rsc1.dtype() == torch::kFloat && rsc1.is_contiguous() && rsc1.numel() == M, "rsc1");
    const __half* s2 = nullptr;
    uint8_t* h2 = nullptr;
    float* r2 = nullptr;
    if (suh2.has_value() && xh8_2.has_value() && rsc2.has_value()) {
        TORCH_CHECK(suh2->dtype() == torch::kHalf && suh2->is_contiguous() && suh2->numel() == Kin, "suh2");
        TORCH_CHECK(xh8_2->is_contiguous() && xh8_2->element_size() == 1 && xh8_2->numel() == (int64_t)M * Kin, "xh8_2");
        TORCH_CHECK(rsc2->dtype() == torch::kFloat && rsc2->is_contiguous() && rsc2->numel() == M, "rsc2");
        s2 = (const __half*)suh2->data_ptr();
        h2 = reinterpret_cast<uint8_t*>(xh8_2->data_ptr());
        r2 = (float*)rsc2->data_ptr();
    }
    if (M == 0) return;
    const size_t smem = (size_t)2 * Kin * sizeof(uint16_t);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(hy4_rot_in_multi_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    hy4_rot_in_multi_fp8_kernel<<<dim3(M), 256, smem, st>>>(
        (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0),
        (const __half*)suh0.data_ptr(), (const __half*)suh1.data_ptr(), s2,
        reinterpret_cast<uint8_t*>(xh8_0.data_ptr()), (float*)rsc0.data_ptr(),
        reinterpret_cast<uint8_t*>(xh8_1.data_ptr()), (float*)rsc1.data_ptr(),
        h2, r2, M, Kin);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "hy4_exl3_rot_in_multi_fp8 launch failed");
}

void hy4_exl3_mul_sigmoid_rot_in_fp8(
        torch::Tensor x, torch::Tensor g, torch::Tensor suh,
        torch::Tensor xh8, torch::Tensor row_scale) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)x.size(0), Kin = (int)x.size(1);
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0 && Kin % 128 == 0, "x");
    TORCH_CHECK(g.dtype() == torch::kBFloat16 && g.dim() == 2 && g.stride(1) == 1 && g.stride(0) % 4 == 0 && g.size(0) == M && g.size(1) == Kin, "g");
    TORCH_CHECK(suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.numel() == Kin, "suh");
    TORCH_CHECK(xh8.is_contiguous() && xh8.element_size() == 1 && xh8.numel() == (int64_t)M * Kin, "xh8");
    TORCH_CHECK(row_scale.dtype() == torch::kFloat && row_scale.is_contiguous() && row_scale.numel() == M, "row_scale");
    if (M == 0) return;
    const size_t smem = (size_t)Kin * sizeof(__half);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(hy4_mul_sigmoid_rot_in_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    hy4_mul_sigmoid_rot_in_fp8_kernel<<<dim3(M), 256, smem, st>>>(
        (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0),
        (const __nv_bfloat16*)g.data_ptr(), (int)g.stride(0),
        (const __half*)suh.data_ptr(),
        reinterpret_cast<uint8_t*>(xh8.data_ptr()),
        (float*)row_scale.data_ptr(), M, Kin);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "hy4_exl3_mul_sigmoid_rot_in_fp8 launch failed");
}

void hy4_exl3_silu_mul_rot_in_fp8(
        torch::Tensor g, torch::Tensor u, torch::Tensor suh,
        torch::Tensor xh8, torch::Tensor row_scale) {
    const at::cuda::OptionalCUDAGuard guard(g.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)g.size(0), Kin = (int)g.size(1);
    TORCH_CHECK(g.dtype() == torch::kBFloat16 && g.dim() == 2 && g.stride(1) == 1 && g.stride(0) % 4 == 0 && Kin % 128 == 0, "g");
    TORCH_CHECK(u.dtype() == torch::kBFloat16 && u.dim() == 2 && u.stride(1) == 1 && u.stride(0) % 4 == 0 && u.size(0) == M && u.size(1) == Kin, "u");
    TORCH_CHECK(suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.numel() == Kin, "suh");
    TORCH_CHECK(xh8.is_contiguous() && xh8.element_size() == 1 && xh8.numel() == (int64_t)M * Kin, "xh8");
    TORCH_CHECK(row_scale.dtype() == torch::kFloat && row_scale.is_contiguous() && row_scale.numel() == M, "row_scale");
    if (M == 0) return;
    const size_t smem = (size_t)Kin * sizeof(__half);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(hy4_silu_mul_rot_in_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    hy4_silu_mul_rot_in_fp8_kernel<<<dim3(M), 256, smem, st>>>(
        (const __nv_bfloat16*)g.data_ptr(), (int)g.stride(0),
        (const __nv_bfloat16*)u.data_ptr(), (int)u.stride(0),
        (const __half*)suh.data_ptr(),
        reinterpret_cast<uint8_t*>(xh8.data_ptr()),
        (float*)row_scale.data_ptr(), M, Kin);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "hy4_exl3_silu_mul_rot_in_fp8 launch failed");
}

void hy4_exl3_combine_rot_prefill_fp8(
        torch::Tensor yd, torch::Tensor ids, torch::Tensor wts, torch::Tensor suh,
        torch::Tensor xh8, torch::Tensor row_scale) {
    const at::cuda::OptionalCUDAGuard guard(yd.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)ids.size(0), S = (int)ids.size(1), Kin = (int)yd.size(1);
    TORCH_CHECK(yd.dtype() == torch::kFloat && yd.is_contiguous() && yd.size(0) == (int64_t)M * S && Kin % 128 == 0, "yd");
    TORCH_CHECK(ids.dtype() == torch::kInt && ids.is_contiguous() && wts.dtype() == torch::kFloat && wts.is_contiguous() && S <= 64, "ids/wts");
    TORCH_CHECK(suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.numel() == Kin, "suh");
    TORCH_CHECK(xh8.is_contiguous() && xh8.element_size() == 1 && xh8.numel() == (int64_t)M * Kin, "xh8");
    TORCH_CHECK(row_scale.dtype() == torch::kFloat && row_scale.is_contiguous() && row_scale.numel() == M, "row_scale");
    if (M == 0) return;
    const size_t smem = (size_t)Kin * sizeof(__half);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(hy4_combine_rot_prefill_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    hy4_combine_rot_prefill_fp8_kernel<<<dim3(M), 256, smem, st>>>(
        (const float*)yd.data_ptr(), (const int*)ids.data_ptr(), (const float*)wts.data_ptr(), S,
        (const __half*)suh.data_ptr(),
        reinterpret_cast<uint8_t*>(xh8.data_ptr()),
        (float*)row_scale.data_ptr(), M, Kin);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "hy4_exl3_combine_rot_prefill_fp8 launch failed");
}

void hy4_exl3_rot_out_bf16(torch::Tensor yp, torch::Tensor row_scale, torch::Tensor svh, torch::Tensor y) {
    const at::cuda::OptionalCUDAGuard guard(yp.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(yp.dtype() == torch::kBFloat16 && yp.dim() == 2 && yp.stride(1) == 1 && yp.stride(0) % 4 == 0, "yp bf16");
    TORCH_CHECK(y.dtype() == torch::kBFloat16 && y.dim() == 2 && y.stride(1) == 1 && y.stride(0) % 4 == 0, "y bf16");
    const int M = (int)yp.size(0), N = (int)yp.size(1);
    TORCH_CHECK(row_scale.dtype() == torch::kFloat && row_scale.is_contiguous() && row_scale.numel() == M, "row_scale");
    TORCH_CHECK(N % 128 == 0 && y.size(0) == M && y.size(1) == N && svh.dtype() == torch::kHalf && svh.numel() == N, "rot_out shapes");
    if (M == 0) return;
    hy4_rot_out_bf16_kernel<<<dim3((N / 128 + 3) / 4, M), 128, 0, st>>>(
        (const __nv_bfloat16*)yp.data_ptr(), (int)yp.stride(0),
        (const float*)row_scale.data_ptr(),
        (const __half*)svh.data_ptr(),
        (__nv_bfloat16*)y.data_ptr(), (int)y.stride(0), M, N);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "hy4_exl3_rot_out_bf16 launch failed");
}

void hy4_pair_rot_fp8(
        torch::Tensor x, int64_t S,
        torch::Tensor cnt, torch::Tensor pstart, torch::Tensor iend16, torch::Tensor dst,
        torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv,
        torch::Tensor xh8, torch::Tensor row_scale) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int R = (int)xh8.size(1), Kin = (int)xh8.size(2), G = (int)cnt.numel();
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0, "x bf16");
    TORCH_CHECK(xh8.is_contiguous() && xh8.element_size() == 1 && xh8.size(0) == 2 && R % 16 == 0 && Kin % 128 == 0, "xh8");
    TORCH_CHECK(row_scale.dtype() == torch::kFloat && row_scale.is_contiguous() && row_scale.size(0) == 2 && row_scale.size(1) == R, "row_scale");
    if (R == 0) return;
    const size_t smem = (size_t)32 * Kin;
    TORCH_CHECK(smem <= 96 * 1024, "hy4_pair_rot_fp8: Kin too large for SMEM ", Kin);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(hy4_pair_rot_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    hy4_pair_rot_fp8_kernel<<<dim3(R / 16), dim3(256), smem, st>>>(
        (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0), (int)S,
        (const int*)cnt.data_ptr(), (const int*)pstart.data_ptr(), (const int*)iend16.data_ptr(),
        (const int*)dst.data_ptr(), G, moe_args_fp8(tr, kb, su, sv),
        reinterpret_cast<uint8_t*>(xh8.data_ptr()), (float*)row_scale.data_ptr(), R, Kin);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "hy4_pair_rot_fp8 launch failed");
}

void hy4_plan_iend128(torch::Tensor cnt, torch::Tensor iend128) {
    const at::cuda::OptionalCUDAGuard guard(cnt.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int G = (int)cnt.numel();
    TORCH_CHECK(cnt.dtype() == torch::kInt && cnt.is_contiguous() && G > 0 && G <= 1024, "cnt");
    TORCH_CHECK(iend128.dtype() == torch::kInt && iend128.is_contiguous() && iend128.numel() == G, "iend128");
    hy4_plan_iend128_kernel<<<dim3(1), dim3(1024), 0, st>>>((const int*)cnt.data_ptr(), G, (int*)iend128.data_ptr());
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "hy4_plan_iend128 launch failed");
}

void hy4_prefill_gud_fp8_kb(
        torch::Tensor xh8, torch::Tensor row_scale,
        torch::Tensor cnt, torch::Tensor pstart, torch::Tensor iend,
        torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv,
        torch::Tensor xd, int64_t items, int64_t gu_kb, int64_t bm, double lim) {
    const at::cuda::OptionalCUDAGuard guard(xh8.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int R = (int)xh8.size(1), H = (int)xh8.size(2), I = (int)xd.size(2), G = (int)cnt.numel();
    TORCH_CHECK(xh8.is_contiguous() && xh8.element_size() == 1 && xh8.size(0) == 2 && R % 16 == 0 && H % 128 == 0, "xh8");
    TORCH_CHECK(row_scale.dtype() == torch::kFloat && row_scale.is_contiguous() && row_scale.size(0) == 2 && row_scale.size(1) == R, "row_scale");
    TORCH_CHECK(xd.dtype() == torch::kHalf && xd.is_contiguous() && xd.size(0) == 1 && xd.size(1) == R && I % 128 == 0, "xd");
    TORCH_CHECK(gu_kb == 35 || gu_kb == 4, "hy4_prefill_gud_fp8_kb supports gu_kb 35 or 4");
    TORCH_CHECK(bm == 64 || bm == 128, "hy4_prefill_gud_fp8_kb supports bm 64 or 128");
    if (items == 0) return;
    const float clim = lim > 0.0 ? (float)at::BFloat16((float)lim) : 0.0f;
    const MoEArgsFP8 args = moe_args_fp8(tr, kb, su, sv);
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(xh8.data_ptr());
    const float* rp = (const float*)row_scale.data_ptr();
    const int* cp = (const int*)cnt.data_ptr();
    const int* pp = (const int*)pstart.data_ptr();
    const int* ip = (const int*)iend.data_ptr();
    __half* xdp = (__half*)xd.data_ptr();
    if (gu_kb == 35 && bm == 64)       launch_gud_fp8_2x4<35, 64>(xp, rp, R, H, I, cp, pp, ip, G, args, xdp, items, clim, st);
    else if (gu_kb == 35 && bm == 128) launch_gud_fp8_2x4<35, 128>(xp, rp, R, H, I, cp, pp, ip, G, args, xdp, items, clim, st);
    else if (gu_kb == 4 && bm == 64)   launch_gud_fp8_2x4<4, 64>(xp, rp, R, H, I, cp, pp, ip, G, args, xdp, items, clim, st);
    else                               launch_gud_fp8_2x4<4, 128>(xp, rp, R, H, I, cp, pp, ip, G, args, xdp, items, clim, st);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "hy4_prefill_gud_fp8_kb launch failed");
}

void hy4_prefill_down_fp16_kb(
        torch::Tensor xd,
        torch::Tensor cnt, torch::Tensor pstart, torch::Tensor iend, torch::Tensor dst,
        torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv,
        torch::Tensor yd, int64_t items, int64_t dn_kb, int64_t bm) {
    const at::cuda::OptionalCUDAGuard guard(xd.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int R = (int)xd.size(1), I = (int)xd.size(2), H = (int)yd.size(1), G = (int)cnt.numel();
    TORCH_CHECK(xd.dtype() == torch::kHalf && xd.is_contiguous() && xd.size(0) == 1 && R % 16 == 0 && I % 128 == 0, "xd");
    TORCH_CHECK(yd.dtype() == torch::kFloat && yd.is_contiguous() && H % 128 == 0, "yd");
    TORCH_CHECK(dn_kb == 35 || dn_kb == 4 || dn_kb == 5, "hy4_prefill_down_fp16_kb supports dn_kb 35, 4, 5");
    TORCH_CHECK(bm == 64 || bm == 128, "hy4_prefill_down_fp16_kb supports bm 64 or 128");
    if (items == 0) return;
    const MoEArgsFP8 args = moe_args_fp8(tr, kb, su, sv);
    const __half* xdp = (const __half*)xd.data_ptr();
    const int* cp = (const int*)cnt.data_ptr();
    const int* pp = (const int*)pstart.data_ptr();
    const int* ip = (const int*)iend.data_ptr();
    const int* dp = (const int*)dst.data_ptr();
    float* ydp = (float*)yd.data_ptr();
    if (dn_kb == 35 && bm == 64)       launch_down_fp16_2x4<35, 64>(xdp, R, I, H, cp, pp, ip, dp, G, args, ydp, items, st);
    else if (dn_kb == 35 && bm == 128) launch_down_fp16_2x4<35, 128>(xdp, R, I, H, cp, pp, ip, dp, G, args, ydp, items, st);
    else if (dn_kb == 4 && bm == 64)   launch_down_fp16_2x4<4, 64>(xdp, R, I, H, cp, pp, ip, dp, G, args, ydp, items, st);
    else if (dn_kb == 4 && bm == 128)  launch_down_fp16_2x4<4, 128>(xdp, R, I, H, cp, pp, ip, dp, G, args, ydp, items, st);
    else if (dn_kb == 5 && bm == 64)   launch_down_fp16_2x4<5, 64>(xdp, R, I, H, cp, pp, ip, dp, G, args, ydp, items, st);
    else                               launch_down_fp16_2x4<5, 128>(xdp, R, I, H, cp, pp, ip, dp, G, args, ydp, items, st);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "hy4_prefill_down_fp16_kb launch failed");
}
