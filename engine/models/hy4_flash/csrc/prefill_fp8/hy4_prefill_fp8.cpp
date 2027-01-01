#include <torch/extension.h>

void hy4_exl3_recon_fp8(torch::Tensor t, torch::Tensor wi8, int64_t kb, int64_t n0);
void hy4_exl3_rot_in_fp8(torch::Tensor x, torch::Tensor suh, torch::Tensor xh8, torch::Tensor row_scale);
void hy4_exl3_rot_in_multi_fp8(
    torch::Tensor x,
    torch::Tensor suh0, torch::Tensor suh1, c10::optional<torch::Tensor> suh2,
    torch::Tensor xh8_0, torch::Tensor rsc0,
    torch::Tensor xh8_1, torch::Tensor rsc1,
    c10::optional<torch::Tensor> xh8_2, c10::optional<torch::Tensor> rsc2);
void hy4_exl3_mul_sigmoid_rot_in_fp8(
    torch::Tensor x, torch::Tensor g, torch::Tensor suh,
    torch::Tensor xh8, torch::Tensor row_scale);
void hy4_exl3_silu_mul_rot_in_fp8(
    torch::Tensor g, torch::Tensor u, torch::Tensor suh,
    torch::Tensor xh8, torch::Tensor row_scale);
void hy4_exl3_combine_rot_prefill_fp8(
    torch::Tensor yd, torch::Tensor ids, torch::Tensor wts, torch::Tensor suh,
    torch::Tensor xh8, torch::Tensor row_scale);
void hy4_exl3_rot_out_bf16(
    torch::Tensor yp, torch::Tensor row_scale, torch::Tensor svh, torch::Tensor y);
void hy4_pair_rot_fp8(
    torch::Tensor x, int64_t S,
    torch::Tensor cnt, torch::Tensor pstart, torch::Tensor iend16, torch::Tensor dst,
    torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv,
    torch::Tensor xh8, torch::Tensor row_scale);
void hy4_plan_iend128(torch::Tensor cnt, torch::Tensor iend128);
void hy4_prefill_gud_fp8_kb(
    torch::Tensor xh8, torch::Tensor row_scale,
    torch::Tensor cnt, torch::Tensor pstart, torch::Tensor iend,
    torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv,
    torch::Tensor xd, int64_t items, int64_t gu_kb, int64_t bm, double lim);
void hy4_prefill_down_fp16_kb(
    torch::Tensor xd,
    torch::Tensor cnt, torch::Tensor pstart, torch::Tensor iend, torch::Tensor dst,
    torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv,
    torch::Tensor yd, int64_t items, int64_t dn_kb, int64_t bm);
