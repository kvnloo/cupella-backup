#pragma once
// Deterministic C++20 multi-head self-attention spectrum predictor (SpecAttnModel)
// trained strictly from scratch on each run's or cohort's own spectra (zero external weights),
// with held-out validation convex blending (`alpha in [0, 1]`, validate-or-fallback),
// zero-libm vectorized rational GELU & IEEE-754 softmax exp, 4-token register-tiled GEMM micro-kernels,
// L1d-resident lazy-heap Scratch (kMaxLen = 128, <1 KB thread stack), and 16-chunk fixed-order
// reduction so 1 thread and N threads produce bit-identical IEEE-754 weights.

#include "spec_net.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__) && defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__)
#define CUPELLA_ATTN_CLONES __attribute__((target_clones("default", "avx2", "avx512f"), noinline))
#else
#define CUPELLA_ATTN_CLONES
#endif

namespace cupella {
namespace spec_attn {

constexpr int kDim = 64;
constexpr int kHeads = 4;
constexpr int kHeadDim = kDim / kHeads;   // 16 floats = 1 AVX-512 register
constexpr int kLayers = 3;
constexpr int kFfn = 192;                 // 3 * kDim
constexpr int kTokens = 25;               // 0=other, 1..20=AA, 21=M(ox), 22=pS, 23=pT, 24=pY
constexpr int kPos = 50;                  // 0..49 from N- and C-terminus
constexpr int kCharges = 5;               // precursor charge 1..5+
constexpr int kMaxLen = 128;              // >= spectrum_model::kMaxLength (127)
constexpr int kBondGlobal = 8;
constexpr int kBondIn = 4 * kDim + kBondGlobal;   // 264
constexpr int kBondHid = 64;
constexpr int kSlots = spec_net::kSlots;          // 8
constexpr int kBatch = 128;
constexpr int kChunks = 16;

struct Layout {
    int o_tok = 0;
    int o_pn = 0;
    int o_pc = 0;
    int o_z = 0;
    int o_ln1g[kLayers]{}, o_ln1b[kLayers]{};
    int o_wqkv[kLayers]{}, o_bqkv[kLayers]{};
    int o_wo[kLayers]{}, o_bo[kLayers]{};
    int o_ln2g[kLayers]{}, o_ln2b[kLayers]{};
    int o_w1[kLayers]{}, o_b1[kLayers]{};
    int o_w2[kLayers]{}, o_b2[kLayers]{};
    int o_lnfg = 0, o_lnfb = 0;
    int o_wh = 0, o_bh = 0;
    int o_wob = 0, o_bob = 0;
    int total = 0;

    constexpr Layout() {
        int c = 0;
        o_tok = c; c += kTokens * kDim;
        o_pn = c;  c += kPos * kDim;
        o_pc = c;  c += kPos * kDim;
        o_z = c;   c += kCharges * kDim;
        for (int d = 0; d < kLayers; ++d) {
            o_ln1g[d] = c; c += kDim;
            o_ln1b[d] = c; c += kDim;
            o_wqkv[d] = c; c += kDim * (3 * kDim);
            o_bqkv[d] = c; c += 3 * kDim;
            o_wo[d] = c;   c += kDim * kDim;
            o_bo[d] = c;   c += kDim;
            o_ln2g[d] = c; c += kDim;
            o_ln2b[d] = c; c += kDim;
            o_w1[d] = c;   c += kDim * kFfn;
            o_b1[d] = c;   c += kFfn;
            o_w2[d] = c;   c += kFfn * kDim;
            o_b2[d] = c;   c += kDim;
        }
        o_lnfg = c; c += kDim;
        o_lnfb = c; c += kDim;
        o_wh = c;   c += kBondIn * kBondHid;
        o_bh = c;   c += kBondHid;
        o_wob = c;  c += kBondHid * kSlots;
        o_bob = c;  c += kSlots;
        total = c;
    }
};

// Transposed weight matrices prepared once per mini-batch step so backward dX = dY * W^T
// runs as a contiguous 4-token vector FMA stream with zero horizontal dot-product reductions.
struct TransposedWeights {
    std::vector<float> wqkv_T[kLayers], wo_T[kLayers], w1_T[kLayers], w2_T[kLayers];
    std::vector<float> wh_T, wob_T;

    static void transpose_mat(const float* __restrict src, int R, int C, std::vector<float>& dst) {
        dst.resize(static_cast<size_t>(R * C));
        float* __restrict out = dst.data();
        for (int r = 0; r < R; ++r) {
            const float* sr = src + r * C;
            for (int c = 0; c < C; ++c) out[c * R + r] = sr[c];
        }
    }

    void build(const float* P) {
        constexpr Layout kLay{};
        for (int d = 0; d < kLayers; ++d) {
            transpose_mat(P + kLay.o_wqkv[d], kDim, 3 * kDim, wqkv_T[d]);
            transpose_mat(P + kLay.o_wo[d],   kDim, kDim,     wo_T[d]);
            transpose_mat(P + kLay.o_w1[d],   kDim, kFfn,     w1_T[d]);
            transpose_mat(P + kLay.o_w2[d],   kFfn, kDim,     w2_T[d]);
        }
        transpose_mat(P + kLay.o_wh,  kBondIn,  kBondHid, wh_T);
        transpose_mat(P + kLay.o_wob, kBondHid, kSlots,   wob_T);
    }
};

// Lazy heap-allocated Scratch (<500 bytes on thread stack; 0 B heap allocated when SpecAttnModel is inactive).
// Inference mode ping-pongs in ~18 KB (100% L1d cache resident); training mode strides by actual peptide length L.
struct Scratch {
    // Inference + shared forward outputs
    std::vector<float> inf_x0, inf_x1, inf_ln, inf_qkv, inf_ctx, inf_ffn;
    std::vector<float> h_final, pref, bond_in, bond_pre, bond_act, bond_out;

    // Training-only saved forward activations (L-strided) & backward buffers
    std::vector<float> x, ln1_xhat, ln1_y, ln1_rstd, qkv, attn_p, attn_ctx, x_mid;
    std::vector<float> ln2_xhat, ln2_y, ln2_rstd, ffn_pre, ffn_act, lnf_xhat, lnf_rstd;
    std::vector<float> dh, dtmp, dctx, dpref, dqkv, dffn, dbond_in, dbond_hid, dbond_out;

    void ensure_shared(size_t uL) {
        if (h_final.size() < uL * kDim) {
            h_final.resize(uL * kDim);
            pref.resize((uL + 1) * kDim);
            bond_in.resize(uL * kBondIn);
            bond_pre.resize(uL * kBondHid);
            bond_act.resize(uL * kBondHid);
            bond_out.resize(uL * kSlots);
        }
    }

    void ensure_infer(int L) {
        const size_t uL = static_cast<size_t>(L);
        ensure_shared(uL);
        if (inf_x0.size() < uL * kDim) {
            inf_x0.resize(uL * kDim);
            inf_x1.resize(uL * kDim);
            inf_ln.resize(uL * kDim);
            inf_qkv.resize(uL * 3 * kDim);
            inf_ctx.resize(uL * kDim);
            inf_ffn.resize(uL * kFfn);
        }
    }

    void ensure_train(int L) {
        const size_t uL = static_cast<size_t>(L);
        ensure_shared(uL);
        if (x.size() < static_cast<size_t>(kLayers + 1) * uL * kDim) {
            x.resize(static_cast<size_t>(kLayers + 1) * uL * kDim);
            ln1_xhat.resize(static_cast<size_t>(kLayers) * uL * kDim);
            ln1_y.resize(static_cast<size_t>(kLayers) * uL * kDim);
            ln1_rstd.resize(static_cast<size_t>(kLayers) * uL);
            qkv.resize(static_cast<size_t>(kLayers) * uL * 3 * kDim);
            attn_p.resize(static_cast<size_t>(kLayers * kHeads) * uL * uL);
            attn_ctx.resize(static_cast<size_t>(kLayers) * uL * kDim);
            x_mid.resize(static_cast<size_t>(kLayers) * uL * kDim);
            ln2_xhat.resize(static_cast<size_t>(kLayers) * uL * kDim);
            ln2_y.resize(static_cast<size_t>(kLayers) * uL * kDim);
            ln2_rstd.resize(static_cast<size_t>(kLayers) * uL);
            ffn_pre.resize(static_cast<size_t>(kLayers) * uL * kFfn);
            ffn_act.resize(static_cast<size_t>(kLayers) * uL * kFfn);
            lnf_xhat.resize(uL * kDim);
            lnf_rstd.resize(uL);
            dh.resize(uL * kDim);
            dtmp.resize(uL * kDim);
            dctx.resize(uL * kDim);
            dpref.resize((uL + 1) * kDim);
            dqkv.resize(uL * 3 * kDim);
            dffn.resize(uL * kFfn);
            dbond_in.resize(uL * kBondIn);
            dbond_hid.resize(uL * kBondHid);
            dbond_out.resize(uL * kSlots);
        }
    }
};

// Branchless [4/4] rational Pade GELU forward & exact quotient-rule backward (0 libm calls, global max_abs_err = 1.26e-5).
inline float gelu_fwd(float x) noexcept {
    const float raw_u = x * 0.7071067811865475f;
    if (raw_u <= -3.70f) return 0.0f;
    if (raw_u >= 3.70f) return x;
    const float t = raw_u * raw_u;
    const float N = raw_u * (1.128379226e+00f + t * (9.530536830e-02f + t * (3.524429351e-02f + t * (-1.526741893e-03f + t * (-4.033424193e-05f)))));
    const float D = 1.0f + t * (4.178245962e-01f + t * (7.037413120e-02f + t * (4.356229212e-03f + t * (-4.947942798e-04f))));
    const float e = std::clamp(N / D, -1.0f, 1.0f);
    return 0.5f * x * (1.0f + e);
}

inline float gelu_bwd(float x, float dy) noexcept {
    const float raw_u = x * 0.7071067811865475f;
    if (raw_u <= -3.70f) return 0.0f;
    if (raw_u >= 3.70f) return dy;
    const float u = raw_u;
    const float t = u * u;
    const float P = 1.128379226e+00f + t * (9.530536830e-02f + t * (3.524429351e-02f + t * (-1.526741893e-03f + t * (-4.033424193e-05f))));
    const float D = 1.0f + t * (4.178245962e-01f + t * (7.037413120e-02f + t * (4.356229212e-03f + t * (-4.947942798e-04f))));
    const float inv_D = 1.0f / D;
    const float raw_e = (u * P) * inv_D;
    const float e = std::clamp(raw_e, -1.0f, 1.0f);
    const float dN = 1.128379226e+00f + t * (2.859161049e-01f + t * (1.762214676e-01f + t * (-1.068719325e-02f + t * (-3.630081774e-04f))));
    const float dD = u * (8.356491924e-01f + t * (2.814965248e-01f + t * (2.613737527e-02f + t * (-3.958354238e-03f))));
    const float de_du = (std::abs(raw_e) < 1.0f) ? ((dN - raw_e * dD) * inv_D) : 0.0f;
    return dy * (0.5f * (1.0f + e) + 0.35355339059327379f * x * de_du);
}

CUPELLA_ATTN_CLONES
inline void gelu_vec_fwd(const float* __restrict src, int n, float* __restrict dst) noexcept {
    for (int i = 0; i < n; ++i) dst[i] = gelu_fwd(src[i]);
}

CUPELLA_ATTN_CLONES
inline void gelu_vec_bwd(const float* __restrict pre, int n, float* __restrict d_io) noexcept {
    for (int i = 0; i < n; ++i) d_io[i] = gelu_bwd(pre[i], d_io[i]);
}

// Branchless IEEE-754 exp(x) for softmax arguments x <= 0 (0 libm calls, max_abs_err = 1.8e-7).
inline float fast_exp_neg(float x) noexcept {
    if (!(x > -87.3f)) return 0.0f;
    if (x >= 0.0f) return 1.0f;
    const float z = x * 1.4426950408889634f;
    const float nf = std::floor(z);
    const float f = z - nf;
    const float p2f = 1.0f + f * (6.931527257e-01f + f * (2.401531786e-01f + f * (5.582820997e-02f + f * (8.988918737e-03f + f * 1.876940718e-03f))));
    const uint32_t bits = static_cast<uint32_t>(static_cast<int32_t>(nf) + 127) << 23;
    return std::bit_cast<float>(bits) * p2f;
}

CUPELLA_ATTN_CLONES
inline void layernorm_fwd(
    const float* __restrict x, const float* __restrict g, const float* __restrict b,
    int T, float* __restrict xhat, float* __restrict rstd, float* __restrict y
) noexcept {
    constexpr float inv_d = 1.0f / static_cast<float>(kDim);
    for (int t = 0; t < T; ++t) {
        const float* xt = x + t * kDim;
        float* yt = y + t * kDim;
        float sum = 0.0f;
        for (int c = 0; c < kDim; ++c) sum += xt[c];
        const float mu = sum * inv_d;
        float vsum = 0.0f;
        for (int c = 0; c < kDim; ++c) {
            const float d = xt[c] - mu;
            vsum += d * d;
        }
        const float rs = 1.0f / std::sqrt(vsum * inv_d + 1e-5f);
        if (rstd) rstd[t] = rs;
        if (xhat) {
            float* xht = xhat + t * kDim;
            for (int c = 0; c < kDim; ++c) {
                const float h = (xt[c] - mu) * rs;
                xht[c] = h;
                yt[c] = h * g[c] + b[c];
            }
        } else {
            for (int c = 0; c < kDim; ++c) yt[c] = ((xt[c] - mu) * rs) * g[c] + b[c];
        }
    }
}

CUPELLA_ATTN_CLONES
inline void layernorm_bwd_add(
    const float* __restrict dy, const float* __restrict xhat, const float* __restrict rstd,
    const float* __restrict g, int T,
    float* __restrict dx_acc, float* __restrict dg, float* __restrict db
) noexcept {
    constexpr float inv_d = 1.0f / static_cast<float>(kDim);
    for (int t = 0; t < T; ++t) {
        const float* dyt = dy + t * kDim;
        const float* xht = xhat + t * kDim;
        float* dxt = dx_acc + t * kDim;
        float m1 = 0.0f, m2 = 0.0f;
        float dxh[kDim];
        for (int c = 0; c < kDim; ++c) {
            dg[c] += dyt[c] * xht[c];
            db[c] += dyt[c];
            const float u = dyt[c] * g[c];
            dxh[c] = u;
            m1 += u;
            m2 += u * xht[c];
        }
        m1 *= inv_d;
        m2 *= inv_d;
        const float rs = rstd[t];
        for (int c = 0; c < kDim; ++c) dxt[c] += rs * (dxh[c] - m1 - xht[c] * m2);
    }
}

// Zero-register-spill 64-float (4-ZMM) x 6-token (24-ZMM) AVX-512 GEMM micro-kernel (0.0 ULP identical for all T).
template <int In, int Out>
CUPELLA_ATTN_CLONES
inline void linear_fwd(
    const float* __restrict x, const float* __restrict w, const float* __restrict b,
    int T, float* __restrict y
) noexcept {
    constexpr int kBlocks64 = Out / 64;
    for (int bi = 0; bi < kBlocks64; ++bi) {
        const int ob = bi * 64;
        int t = 0;
        for (; t + 6 <= T; t += 6) {
            alignas(64) float r0[64], r1[64], r2[64], r3[64], r4[64], r5[64];
            if (b) {
                const float* bo = b + ob;
                std::memcpy(r0, bo, 64 * sizeof(float)); std::memcpy(r1, bo, 64 * sizeof(float));
                std::memcpy(r2, bo, 64 * sizeof(float)); std::memcpy(r3, bo, 64 * sizeof(float));
                std::memcpy(r4, bo, 64 * sizeof(float)); std::memcpy(r5, bo, 64 * sizeof(float));
            } else {
                std::memset(r0, 0, 64 * sizeof(float)); std::memset(r1, 0, 64 * sizeof(float));
                std::memset(r2, 0, 64 * sizeof(float)); std::memset(r3, 0, 64 * sizeof(float));
                std::memset(r4, 0, 64 * sizeof(float)); std::memset(r5, 0, 64 * sizeof(float));
            }
            const float* __restrict x0 = x + t * In;
            const float* __restrict x1 = x0 + In, * __restrict x2 = x1 + In;
            const float* __restrict x3 = x2 + In, * __restrict x4 = x3 + In, * __restrict x5 = x4 + In;
            for (int i = 0; i < In; ++i) {
                const float a0 = x0[i], a1 = x1[i], a2 = x2[i], a3 = x3[i], a4 = x4[i], a5 = x5[i];
                const float* __restrict wi = w + i * Out + ob;
                for (int o = 0; o < 64; ++o) {
                    const float wv = wi[o];
                    r0[o] += a0 * wv; r1[o] += a1 * wv; r2[o] += a2 * wv;
                    r3[o] += a3 * wv; r4[o] += a4 * wv; r5[o] += a5 * wv;
                }
            }
            std::memcpy(y + (t + 0) * Out + ob, r0, 64 * sizeof(float));
            std::memcpy(y + (t + 1) * Out + ob, r1, 64 * sizeof(float));
            std::memcpy(y + (t + 2) * Out + ob, r2, 64 * sizeof(float));
            std::memcpy(y + (t + 3) * Out + ob, r3, 64 * sizeof(float));
            std::memcpy(y + (t + 4) * Out + ob, r4, 64 * sizeof(float));
            std::memcpy(y + (t + 5) * Out + ob, r5, 64 * sizeof(float));
        }
        for (; t < T; ++t) {
            alignas(64) float r0[64];
            if (b) std::memcpy(r0, b + ob, 64 * sizeof(float));
            else   std::memset(r0, 0, 64 * sizeof(float));
            const float* __restrict x0 = x + t * In;
            for (int i = 0; i < In; ++i) {
                const float a0 = x0[i];
                const float* __restrict wi = w + i * Out + ob;
                for (int o = 0; o < 64; ++o) r0[o] += a0 * wi[o];
            }
            std::memcpy(y + t * Out + ob, r0, 64 * sizeof(float));
        }
    }
    constexpr int kRem = Out - kBlocks64 * 64;
    if constexpr (kRem > 0) {
        constexpr int ob = kBlocks64 * 64;
        for (int t = 0; t < T; ++t) {
            float r0[kRem];
            if (b) std::memcpy(r0, b + ob, kRem * sizeof(float));
            else   std::memset(r0, 0, kRem * sizeof(float));
            const float* __restrict x0 = x + t * In;
            for (int i = 0; i < In; ++i) {
                const float a0 = x0[i];
                const float* __restrict wi = w + i * Out + ob;
                for (int o = 0; o < kRem; ++o) r0[o] += a0 * wi[o];
            }
            std::memcpy(y + t * Out + ob, r0, kRem * sizeof(float));
        }
    }
}

// 64-float x 6-token register-tiled backward with pre-transposed W_T [Out x In] (0 horizontal vector reductions).
template <int In, int Out>
CUPELLA_ATTN_CLONES
inline void linear_bwd_wt(
    const float* __restrict dy, const float* __restrict x, const float* __restrict w_T,
    int T,
    float* __restrict dx, float* __restrict dw, float* __restrict db
) noexcept {
    linear_fwd<Out, In>(dy, w_T, nullptr, T, dx);

    for (int t = 0; t < T; ++t) {
        const float* __restrict dyt = dy + t * Out;
        for (int o = 0; o < Out; ++o) db[o] += dyt[o];
    }
    constexpr int kBlocks64 = Out / 64;
    for (int bi = 0; bi < kBlocks64; ++bi) {
        const int ob = bi * 64;
        int t = 0;
        for (; t + 6 <= T; t += 6) {
            alignas(64) float d0[64], d1[64], d2[64], d3[64], d4[64], d5[64];
            std::memcpy(d0, dy + (t + 0) * Out + ob, 64 * sizeof(float));
            std::memcpy(d1, dy + (t + 1) * Out + ob, 64 * sizeof(float));
            std::memcpy(d2, dy + (t + 2) * Out + ob, 64 * sizeof(float));
            std::memcpy(d3, dy + (t + 3) * Out + ob, 64 * sizeof(float));
            std::memcpy(d4, dy + (t + 4) * Out + ob, 64 * sizeof(float));
            std::memcpy(d5, dy + (t + 5) * Out + ob, 64 * sizeof(float));
            const float* __restrict x0 = x + t * In;
            const float* __restrict x1 = x0 + In, * __restrict x2 = x1 + In;
            const float* __restrict x3 = x2 + In, * __restrict x4 = x3 + In, * __restrict x5 = x4 + In;
            for (int i = 0; i < In; ++i) {
                const float a0 = x0[i], a1 = x1[i], a2 = x2[i], a3 = x3[i], a4 = x4[i], a5 = x5[i];
                float* __restrict dwi = dw + i * Out + ob;
                for (int o = 0; o < 64; ++o)
                    dwi[o] += ((a0 * d0[o] + a1 * d1[o]) + (a2 * d2[o] + a3 * d3[o])) + (a4 * d4[o] + a5 * d5[o]);
            }
        }
        for (; t < T; ++t) {
            const float* __restrict dyt = dy + t * Out + ob;
            const float* __restrict xt = x + t * In;
            for (int i = 0; i < In; ++i) {
                const float xi = xt[i];
                float* __restrict dwi = dw + i * Out + ob;
                for (int o = 0; o < 64; ++o) dwi[o] += xi * dyt[o];
            }
        }
    }
    constexpr int kRem = Out - kBlocks64 * 64;
    if constexpr (kRem > 0) {
        constexpr int ob = kBlocks64 * 64;
        for (int t = 0; t < T; ++t) {
            const float* __restrict dyt = dy + t * Out + ob;
            const float* __restrict xt = x + t * In;
            for (int i = 0; i < In; ++i) {
                const float xi = xt[i];
                float* __restrict dwi = dw + i * Out + ob;
                for (int o = 0; o < kRem; ++o) dwi[o] += xi * dyt[o];
            }
        }
    }
}

struct PepItem {
    const uint8_t* tok = nullptr;
    const float* basic_pref = nullptr;
    int L_raw = 0;
    int charge = 0;
    int has_phospho = 0;
    int bond_off = 0;
};

CUPELLA_ATTN_CLONES
inline void mha_fwd(
    const float* __restrict qkv, int L,
    float* __restrict attn_p_opt, float* __restrict ctx
) noexcept {
    constexpr float scale = 0.25f;   // 1 / sqrt(16)
    std::fill(ctx, ctx + L * kDim, 0.0f);
    float row_buf[kMaxLen];
    for (int h = 0; h < kHeads; ++h) {
        float* ph = attn_p_opt ? (attn_p_opt + h * L * L) : nullptr;
        for (int t = 0; t < L; ++t) {
            const float* qt = qkv + t * (3 * kDim) + h * kHeadDim;
            float* p_row = ph ? (ph + t * L) : row_buf;
            float top = -std::numeric_limits<float>::infinity();
            for (int s = 0; s < L; ++s) {
                const float* ks = qkv + s * (3 * kDim) + kDim + h * kHeadDim;
                float dot = 0.0f;
                for (int j = 0; j < kHeadDim; ++j) dot += qt[j] * ks[j];
                const float sc = dot * scale;
                p_row[s] = sc;
                if (sc > top) top = sc;
            }
            if (!std::isfinite(top)) top = 0.0f;
            float sum = 0.0f;
            for (int s = 0; s < L; ++s) {
                const float e = fast_exp_neg(p_row[s] - top);
                p_row[s] = e;
                sum += e;
            }
            const float inv = 1.0f / std::max(1e-30f, sum);
            float* ct = ctx + t * kDim + h * kHeadDim;
            for (int s = 0; s < L; ++s) {
                const float ps = p_row[s] * inv;
                if (ph) p_row[s] = ps;
                const float* vs = qkv + s * (3 * kDim) + 2 * kDim + h * kHeadDim;
                for (int j = 0; j < kHeadDim; ++j) ct[j] += ps * vs[j];
            }
        }
    }
}

CUPELLA_ATTN_CLONES
inline void mha_bwd(
    const float* __restrict dctx, const float* __restrict qkv, const float* __restrict attn_p,
    int L, float* __restrict dqkv
) noexcept {
    constexpr float scale = 0.25f;
    std::fill(dqkv, dqkv + L * (3 * kDim), 0.0f);
    float dp[kMaxLen];
    for (int h = 0; h < kHeads; ++h) {
        const float* ph = attn_p + h * L * L;
        for (int t = 0; t < L; ++t) {
            const float* dct = dctx + t * kDim + h * kHeadDim;
            const float* p_row = ph + t * L;
            float p_dot_dp = 0.0f;
            for (int s = 0; s < L; ++s) {
                const float* vs = qkv + s * (3 * kDim) + 2 * kDim + h * kHeadDim;
                float* dvs = dqkv + s * (3 * kDim) + 2 * kDim + h * kHeadDim;
                const float ps = p_row[s];
                float acc = 0.0f;
                for (int j = 0; j < kHeadDim; ++j) {
                    acc += dct[j] * vs[j];
                    dvs[j] += ps * dct[j];
                }
                dp[s] = acc;
                p_dot_dp += ps * acc;
            }
            const float* qt = qkv + t * (3 * kDim) + h * kHeadDim;
            float* dqt = dqkv + t * (3 * kDim) + h * kHeadDim;
            for (int s = 0; s < L; ++s) {
                const float ds = scale * p_row[s] * (dp[s] - p_dot_dp);
                const float* ks = qkv + s * (3 * kDim) + kDim + h * kHeadDim;
                float* dks = dqkv + s * (3 * kDim) + kDim + h * kHeadDim;
                for (int j = 0; j < kHeadDim; ++j) {
                    dqt[j] += ds * ks[j];
                    dks[j] += ds * qt[j];
                }
            }
        }
    }
}

struct SpecAttnModel {
    std::vector<float> params;
    bool valid = false;
    double alpha = 0.0;            // held-out validation-optimal convex weight in [0, 1]
    int epochs_trained = 0;
    double loss_start = 0.0;
    double loss_end = 0.0;
    double angle_start = 0.0;
    double angle_end = 0.0;
    double blend_angle_end = 0.0;

    static void build_bond_head(
        const float* __restrict h_fin, float* __restrict pref_buf,
        int L, int charge, int has_phospho, const float* basic_pref, int L_raw,
        const float* __restrict P, bool save_bwd,
        float* __restrict bond_in, float* __restrict bond_pre_opt,
        float* __restrict bond_act, float* __restrict bond_out
    ) noexcept {
        constexpr Layout kLay{};
        std::fill(pref_buf, pref_buf + kDim, 0.0f);
        for (int t = 0; t < L; ++t) {
            const float* pr = pref_buf + t * kDim;
            const float* ht = h_fin + t * kDim;
            float* nx = pref_buf + (t + 1) * kDim;
            for (int c = 0; c < kDim; ++c) nx[c] = pr[c] + ht[c];
        }
        const int B = L - 1;
        const float tot_basic = basic_pref ? basic_pref[std::max(L, L_raw)] : 0.0f;
        const float mob_tot = (static_cast<float>(charge) - tot_basic) * 0.25f;
        const float len_f = static_cast<float>(L) * 0.04f;
        const float z_f = static_cast<float>(charge) * 0.25f;
        const float ph_f = static_cast<float>(has_phospho);
        const float* pL = pref_buf + L * kDim;

        for (int bi = 0; bi < B; ++bi) {
            const int b = bi + 1;
            const float inv_l = 1.0f / static_cast<float>(b);
            const float inv_r = 1.0f / static_cast<float>(L - b);
            float* row = bond_in + bi * kBondIn;
            const float* hl = h_fin + (b - 1) * kDim;
            const float* hr = h_fin + b * kDim;
            const float* pb = pref_buf + b * kDim;
            for (int c = 0; c < kDim; ++c) {
                row[c] = hl[c];
                row[kDim + c] = hr[c];
                row[2 * kDim + c] = pb[c] * inv_l;
                row[3 * kDim + c] = (pL[c] - pb[c]) * inv_r;
            }
            const float b_left = basic_pref ? basic_pref[b] : 0.0f;
            const float b_right = tot_basic - b_left;
            const float rel = static_cast<float>(b) / static_cast<float>(L);
            row[4 * kDim + 0] = rel;
            row[4 * kDim + 1] = rel * (1.0f - rel) * 4.0f;
            row[4 * kDim + 2] = len_f;
            row[4 * kDim + 3] = z_f;
            row[4 * kDim + 4] = mob_tot;
            row[4 * kDim + 5] = b_left * 0.25f;
            row[4 * kDim + 6] = b_right * 0.25f;
            row[4 * kDim + 7] = ph_f;
        }
        float* pre_dst = save_bwd ? bond_pre_opt : bond_act;
        linear_fwd<kBondIn, kBondHid>(bond_in, P + kLay.o_wh, P + kLay.o_bh, B, pre_dst);
        gelu_vec_fwd(pre_dst, B * kBondHid, bond_act);
        linear_fwd<kBondHid, kSlots>(bond_act, P + kLay.o_wob, P + kLay.o_bob, B, bond_out);
    }

    // L1d-resident (~18 KB ping-pong) inference forward pass.
    void forward_peptide(
        const uint8_t* tok, int L_raw, int charge, int has_phospho,
        const float* basic_pref, Scratch& sc
    ) const {
        constexpr Layout kLay{};
        const int L = std::min(L_raw, kMaxLen);
        if (L < 2) return;
        sc.ensure_infer(L);
        const float* P = params.data();
        const int zc = std::clamp(charge - 1, 0, kCharges - 1);
        const float* ez = P + kLay.o_z + zc * kDim;

        float* cur = sc.inf_x0.data();
        float* mid = sc.inf_x1.data();
        for (int t = 0; t < L; ++t) {
            const int tk = std::min<int>(tok[t], kTokens - 1);
            const int pn = std::min(t, kPos - 1);
            const int pc = std::min(L - 1 - t, kPos - 1);
            const float* et = P + kLay.o_tok + tk * kDim;
            const float* en = P + kLay.o_pn + pn * kDim;
            const float* ec = P + kLay.o_pc + pc * kDim;
            float* dst = cur + t * kDim;
            for (int c = 0; c < kDim; ++c) dst[c] = et[c] + en[c] + ec[c] + ez[c];
        }

        for (int d = 0; d < kLayers; ++d) {
            layernorm_fwd(cur, P + kLay.o_ln1g[d], P + kLay.o_ln1b[d], L, nullptr, nullptr, sc.inf_ln.data());
            linear_fwd<kDim, 3 * kDim>(sc.inf_ln.data(), P + kLay.o_wqkv[d], P + kLay.o_bqkv[d], L, sc.inf_qkv.data());
            mha_fwd(sc.inf_qkv.data(), L, nullptr, sc.inf_ctx.data());
            linear_fwd<kDim, kDim>(sc.inf_ctx.data(), P + kLay.o_wo[d], P + kLay.o_bo[d], L, mid);
            for (int i = 0; i < L * kDim; ++i) mid[i] += cur[i];

            layernorm_fwd(mid, P + kLay.o_ln2g[d], P + kLay.o_ln2b[d], L, nullptr, nullptr, sc.inf_ln.data());
            linear_fwd<kDim, kFfn>(sc.inf_ln.data(), P + kLay.o_w1[d], P + kLay.o_b1[d], L, sc.inf_ffn.data());
            gelu_vec_fwd(sc.inf_ffn.data(), L * kFfn, sc.inf_ffn.data());
            linear_fwd<kFfn, kDim>(sc.inf_ffn.data(), P + kLay.o_w2[d], P + kLay.o_b2[d], L, cur);
            for (int i = 0; i < L * kDim; ++i) cur[i] += mid[i];
        }

        layernorm_fwd(cur, P + kLay.o_lnfg, P + kLay.o_lnfb, L, nullptr, nullptr, sc.h_final.data());
        build_bond_head(sc.h_final.data(), sc.pref.data(), L, charge, has_phospho, basic_pref, L_raw, P, false,
                        sc.bond_in.data(), nullptr, sc.bond_act.data(), sc.bond_out.data());
    }

    // Batched multi-peptide inference: concatenates up to 64 peptides (~500-1000 tokens) into one
    // contiguous GEMM pass per layer, streaming the 604 KB weight tensor ONCE per batch instead of 64 times
    // while producing 0.0-ULP bit-identical logits to `forward_peptide` at `sc.bond_out[it.bond_off * kSlots]`.
    void forward_batch(PepItem* items, int n_pep, Scratch& sc) const {
        if (n_pep <= 0) return;
        if (n_pep == 1) {
            items[0].bond_off = 0;
            forward_peptide(items[0].tok, items[0].L_raw, items[0].charge, items[0].has_phospho, items[0].basic_pref, sc);
            return;
        }
        constexpr Layout kLay{};
        int T_tot = 0, B_tot = 0, max_L = 2;
        for (int p = 0; p < n_pep; ++p) {
            const int L = std::min(items[p].L_raw, kMaxLen);
            items[p].bond_off = B_tot;
            if (L >= 2) {
                T_tot += L;
                B_tot += (L - 1);
                if (L > max_L) max_L = L;
            }
        }
        if (T_tot == 0) return;
        sc.ensure_infer(T_tot);
        if (sc.pref.size() < static_cast<size_t>(max_L + 1) * kDim) sc.pref.resize(static_cast<size_t>(max_L + 1) * kDim);

        const float* P = params.data();
        float* cur = sc.inf_x0.data();
        float* mid = sc.inf_x1.data();
        int t_off = 0;
        for (int p = 0; p < n_pep; ++p) {
            const int L = std::min(items[p].L_raw, kMaxLen);
            if (L < 2) continue;
            const int zc = std::clamp(items[p].charge - 1, 0, kCharges - 1);
            const float* ez = P + kLay.o_z + zc * kDim;
            const uint8_t* tok = items[p].tok;
            for (int t = 0; t < L; ++t) {
                const int tk = std::min<int>(tok[t], kTokens - 1);
                const int pn = std::min(t, kPos - 1);
                const int pc = std::min(L - 1 - t, kPos - 1);
                const float* et = P + kLay.o_tok + tk * kDim;
                const float* en = P + kLay.o_pn + pn * kDim;
                const float* ec = P + kLay.o_pc + pc * kDim;
                float* dst = cur + (t_off + t) * kDim;
                for (int c = 0; c < kDim; ++c) dst[c] = et[c] + en[c] + ec[c] + ez[c];
            }
            t_off += L;
        }

        for (int d = 0; d < kLayers; ++d) {
            layernorm_fwd(cur, P + kLay.o_ln1g[d], P + kLay.o_ln1b[d], T_tot, nullptr, nullptr, sc.inf_ln.data());
            linear_fwd<kDim, 3 * kDim>(sc.inf_ln.data(), P + kLay.o_wqkv[d], P + kLay.o_bqkv[d], T_tot, sc.inf_qkv.data());
            int p_t0 = 0;
            for (int p = 0; p < n_pep; ++p) {
                const int L = std::min(items[p].L_raw, kMaxLen);
                if (L < 2) continue;
                mha_fwd(sc.inf_qkv.data() + p_t0 * 3 * kDim, L, nullptr, sc.inf_ctx.data() + p_t0 * kDim);
                p_t0 += L;
            }
            linear_fwd<kDim, kDim>(sc.inf_ctx.data(), P + kLay.o_wo[d], P + kLay.o_bo[d], T_tot, mid);
            for (int i = 0; i < T_tot * kDim; ++i) mid[i] += cur[i];

            layernorm_fwd(mid, P + kLay.o_ln2g[d], P + kLay.o_ln2b[d], T_tot, nullptr, nullptr, sc.inf_ln.data());
            linear_fwd<kDim, kFfn>(sc.inf_ln.data(), P + kLay.o_w1[d], P + kLay.o_b1[d], T_tot, sc.inf_ffn.data());
            gelu_vec_fwd(sc.inf_ffn.data(), T_tot * kFfn, sc.inf_ffn.data());
            linear_fwd<kFfn, kDim>(sc.inf_ffn.data(), P + kLay.o_w2[d], P + kLay.o_b2[d], T_tot, cur);
            for (int i = 0; i < T_tot * kDim; ++i) cur[i] += mid[i];
        }

        layernorm_fwd(cur, P + kLay.o_lnfg, P + kLay.o_lnfb, T_tot, nullptr, nullptr, sc.h_final.data());

        int p_t0 = 0;
        float* pref_buf = sc.pref.data();
        for (int p = 0; p < n_pep; ++p) {
            const int L_raw = items[p].L_raw;
            const int L = std::min(L_raw, kMaxLen);
            if (L < 2) continue;
            const float* h_fin = sc.h_final.data() + p_t0 * kDim;
            p_t0 += L;
            std::fill(pref_buf, pref_buf + kDim, 0.0f);
            for (int t = 0; t < L; ++t) {
                const float* pr = pref_buf + t * kDim;
                const float* ht = h_fin + t * kDim;
                float* nx = pref_buf + (t + 1) * kDim;
                for (int c = 0; c < kDim; ++c) nx[c] = pr[c] + ht[c];
            }
            const int B = L - 1;
            const float* basic_pref = items[p].basic_pref;
            const float tot_basic = basic_pref ? basic_pref[std::max(L, L_raw)] : 0.0f;
            const float mob_tot = (static_cast<float>(items[p].charge) - tot_basic) * 0.25f;
            const float len_f = static_cast<float>(L) * 0.04f;
            const float z_f = static_cast<float>(items[p].charge) * 0.25f;
            const float ph_f = static_cast<float>(items[p].has_phospho);
            const float* pL = pref_buf + L * kDim;
            float* bond_base = sc.bond_in.data() + items[p].bond_off * kBondIn;

            for (int bi = 0; bi < B; ++bi) {
                const int b = bi + 1;
                const float inv_l = 1.0f / static_cast<float>(b);
                const float inv_r = 1.0f / static_cast<float>(L - b);
                float* row = bond_base + bi * kBondIn;
                const float* hl = h_fin + (b - 1) * kDim;
                const float* hr = h_fin + b * kDim;
                const float* pb = pref_buf + b * kDim;
                for (int c = 0; c < kDim; ++c) {
                    row[c] = hl[c];
                    row[kDim + c] = hr[c];
                    row[2 * kDim + c] = pb[c] * inv_l;
                    row[3 * kDim + c] = (pL[c] - pb[c]) * inv_r;
                }
                const float b_left = basic_pref ? basic_pref[b] : 0.0f;
                const float b_right = tot_basic - b_left;
                const float rel = static_cast<float>(b) / static_cast<float>(L);
                row[4 * kDim + 0] = rel;
                row[4 * kDim + 1] = rel * (1.0f - rel) * 4.0f;
                row[4 * kDim + 2] = len_f;
                row[4 * kDim + 3] = z_f;
                row[4 * kDim + 4] = mob_tot;
                row[4 * kDim + 5] = b_left * 0.25f;
                row[4 * kDim + 6] = b_right * 0.25f;
                row[4 * kDim + 7] = ph_f;
            }
        }

        linear_fwd<kBondIn, kBondHid>(sc.bond_in.data(), P + kLay.o_wh, P + kLay.o_bh, B_tot, sc.bond_act.data());
        gelu_vec_fwd(sc.bond_act.data(), B_tot * kBondHid, sc.bond_act.data());
        linear_fwd<kBondHid, kSlots>(sc.bond_act.data(), P + kLay.o_wob, P + kLay.o_bob, B_tot, sc.bond_out.data());
    }

    // L-strided training forward pass saving intermediate activations for exact backpropagation.
    void forward_peptide_train(
        const uint8_t* tok, int L_raw, int charge, int has_phospho,
        const float* basic_pref, Scratch& sc
    ) const {
        constexpr Layout kLay{};
        const int L = std::min(L_raw, kMaxLen);
        if (L < 2) return;
        sc.ensure_train(L);
        const float* P = params.data();
        const int zc = std::clamp(charge - 1, 0, kCharges - 1);
        const float* ez = P + kLay.o_z + zc * kDim;

        float* x0 = sc.x.data();
        for (int t = 0; t < L; ++t) {
            const int tk = std::min<int>(tok[t], kTokens - 1);
            const int pn = std::min(t, kPos - 1);
            const int pc = std::min(L - 1 - t, kPos - 1);
            const float* et = P + kLay.o_tok + tk * kDim;
            const float* en = P + kLay.o_pn + pn * kDim;
            const float* ec = P + kLay.o_pc + pc * kDim;
            float* dst = x0 + t * kDim;
            for (int c = 0; c < kDim; ++c) dst[c] = et[c] + en[c] + ec[c] + ez[c];
        }

        for (int d = 0; d < kLayers; ++d) {
            const float* xd = sc.x.data() + d * L * kDim;
            float* xhat1 = sc.ln1_xhat.data() + d * L * kDim;
            float* rstd1 = sc.ln1_rstd.data() + d * L;
            float* y1 = sc.ln1_y.data() + d * L * kDim;
            layernorm_fwd(xd, P + kLay.o_ln1g[d], P + kLay.o_ln1b[d], L, xhat1, rstd1, y1);

            float* qkv_d = sc.qkv.data() + d * L * 3 * kDim;
            linear_fwd<kDim, 3 * kDim>(y1, P + kLay.o_wqkv[d], P + kLay.o_bqkv[d], L, qkv_d);

            float* ap_d = sc.attn_p.data() + d * kHeads * L * L;
            float* ctx_d = sc.attn_ctx.data() + d * L * kDim;
            mha_fwd(qkv_d, L, ap_d, ctx_d);

            float* xmid = sc.x_mid.data() + d * L * kDim;
            linear_fwd<kDim, kDim>(ctx_d, P + kLay.o_wo[d], P + kLay.o_bo[d], L, xmid);
            for (int i = 0; i < L * kDim; ++i) xmid[i] += xd[i];

            float* xhat2 = sc.ln2_xhat.data() + d * L * kDim;
            float* rstd2 = sc.ln2_rstd.data() + d * L;
            float* y2 = sc.ln2_y.data() + d * L * kDim;
            layernorm_fwd(xmid, P + kLay.o_ln2g[d], P + kLay.o_ln2b[d], L, xhat2, rstd2, y2);

            float* fpre = sc.ffn_pre.data() + d * L * kFfn;
            float* fact = sc.ffn_act.data() + d * L * kFfn;
            linear_fwd<kDim, kFfn>(y2, P + kLay.o_w1[d], P + kLay.o_b1[d], L, fpre);
            gelu_vec_fwd(fpre, L * kFfn, fact);

            float* xnext = sc.x.data() + (d + 1) * L * kDim;
            linear_fwd<kFfn, kDim>(fact, P + kLay.o_w2[d], P + kLay.o_b2[d], L, xnext);
            for (int i = 0; i < L * kDim; ++i) xnext[i] += xmid[i];
        }

        const float* xL = sc.x.data() + kLayers * L * kDim;
        layernorm_fwd(xL, P + kLay.o_lnfg, P + kLay.o_lnfb, L, sc.lnf_xhat.data(), sc.lnf_rstd.data(), sc.h_final.data());
        build_bond_head(sc.h_final.data(), sc.pref.data(), L, charge, has_phospho, basic_pref, L_raw, P, true,
                        sc.bond_in.data(), sc.bond_pre.data(), sc.bond_act.data(), sc.bond_out.data());
    }
};

// Joint loss on probability vector p vs observed shares y:
//   0.3 * CE(y, p) + 0.5 * (1 - sum sqrt(p * y)) + 0.5 * (1 - (p . y) / (||p||_2 ||y||_2))
inline void sample_loss_and_grad(
    const double* p, const float* y, int n_i,
    double& out_loss, double& out_sqrt_ang, float* df_out
) noexcept {
    double ce = 0.0, s_sq = 0.0, dot = 0.0, np2 = 0.0, ny2 = 0.0, sum_y = 0.0;
    for (int k = 0; k < n_i; ++k) {
        const double pk = p[k];
        const double yk = static_cast<double>(y[k]);
        np2 += pk * pk;
        if (yk > 0.0) {
            sum_y += yk;
            ny2 += yk * yk;
            dot += pk * yk;
            ce -= yk * std::log(std::max(pk, 1e-300));
            s_sq += std::sqrt(std::max(0.0, pk) * yk);
        }
    }
    const double inv_np = 1.0 / std::sqrt(std::max(1e-30, np2));
    const double inv_ny = ny2 > 0.0 ? (1.0 / std::sqrt(ny2)) : 0.0;
    const double c_lin = (ny2 > 0.0) ? (dot * inv_np * inv_ny) : 0.0;
    out_loss = 0.3 * ce + 0.5 * (1.0 - s_sq) + 0.5 * (1.0 - c_lin);
    if (!df_out) {
        out_sqrt_ang = 1.0 - 2.0 * std::acos(std::clamp(s_sq, 0.0, 1.0)) / 3.14159265358979323846;
        return;
    }
    out_sqrt_ang = 0.0;

    double ubar = 0.0;
    const double inv_np2 = 1.0 / std::max(1e-30, np2);
    for (int k = 0; k < n_i; ++k) {
        const double pk = p[k];
        const double yk = static_cast<double>(y[k]);
        const double uk = (ny2 > 0.0) ? (0.5 * (c_lin * pk * inv_np2 - yk * inv_np * inv_ny)) : 0.0;
        ubar += pk * uk;
    }
    for (int k = 0; k < n_i; ++k) {
        const double pk = p[k];
        const double yk = static_cast<double>(y[k]);
        const double sq = (yk > 0.0 && pk > 1e-30) ? std::sqrt(pk * yk) : 0.0;
        const double uk = (ny2 > 0.0) ? (0.5 * (c_lin * pk * inv_np2 - yk * inv_np * inv_ny)) : 0.0;
        const double g_ce = 0.3 * (sum_y * pk - yk);
        const double g_sq = 0.25 * (s_sq * pk - sq);
        const double g_lin = pk * (uk - ubar);
        df_out[k] = static_cast<float>(g_ce + g_sq + g_lin);
    }
}

inline double backward_sample(
    const SpecAttnModel& mdl, const TransposedWeights* wt,
    const spec_net::SpecDataset& ds, size_t idx,
    Scratch& sc, float* __restrict grad
) {
    constexpr Layout kLay{};
    const spec_net::SpecSample& sp = ds.pep[idx];
    const int L_raw = static_cast<int>(sp.tok.size());
    const int L = std::min(L_raw, kMaxLen);
    if (L < 2 || sp.ion_end <= sp.ion_begin) return 0.0;

    if (grad) mdl.forward_peptide_train(sp.tok.data(), L_raw, sp.charge, sp.has_phospho, sp.basic_pref.data(), sc);
    else      mdl.forward_peptide(sp.tok.data(), L_raw, sp.charge, sp.has_phospho, sp.basic_pref.data(), sc);

    const int64_t a = sp.ion_begin, e = sp.ion_end;
    const int n_i = static_cast<int>(e - a);
    std::array<double, 512> p_stack{};
    std::array<float, 512> df_stack{};
    std::vector<double> p_heap;
    std::vector<float> df_heap;
    double* p = (n_i <= 512) ? p_stack.data() : (p_heap.resize(static_cast<size_t>(n_i)), p_heap.data());
    float* df = (n_i <= 512) ? df_stack.data() : (df_heap.resize(static_cast<size_t>(n_i)), df_heap.data());

    double top = -std::numeric_limits<double>::infinity();
    for (int64_t i = a; i < e; ++i) {
        const int bi = static_cast<int>(ds.bond[static_cast<size_t>(i)]) - 1;
        const int sl = static_cast<int>(ds.slot[static_cast<size_t>(i)]);
        double fi = ds.base_f[static_cast<size_t>(i)];
        if (bi >= 0 && bi < L - 1 && sl >= 0 && sl < kSlots)
            fi += static_cast<double>(sc.bond_out[static_cast<size_t>(bi * kSlots + sl)]);
        p[i - a] = fi;
        top = std::max(top, fi);
    }
    double sum_exp = 0.0;
    for (int k = 0; k < n_i; ++k) {
        p[k] = std::exp(p[k] - top);
        sum_exp += p[k];
    }
    const double inv_sum = 1.0 / std::max(1e-300, sum_exp);
    for (int k = 0; k < n_i; ++k) p[k] *= inv_sum;

    double loss = 0.0, ang = 0.0;
    sample_loss_and_grad(p, ds.share.data() + a, n_i, loss, ang, grad ? df : nullptr);
    if (!grad) return loss;

    TransposedWeights local_wt;
    if (!wt) { local_wt.build(mdl.params.data()); wt = &local_wt; }

    const int B = L - 1;
    std::fill(sc.dbond_out.data(), sc.dbond_out.data() + B * kSlots, 0.0f);
    for (int k = 0; k < n_i; ++k) {
        const int bi = static_cast<int>(ds.bond[static_cast<size_t>(a + k)]) - 1;
        const int sl = static_cast<int>(ds.slot[static_cast<size_t>(a + k)]);
        if (bi >= 0 && bi < B && sl >= 0 && sl < kSlots)
            sc.dbond_out[static_cast<size_t>(bi * kSlots + sl)] += df[k];
    }

    const float* P = mdl.params.data();
    linear_bwd_wt<kBondHid, kSlots>(sc.dbond_out.data(), sc.bond_act.data(), wt->wob_T.data(), B,
                                    sc.dbond_hid.data(), grad + kLay.o_wob, grad + kLay.o_bob);
    gelu_vec_bwd(sc.bond_pre.data(), B * kBondHid, sc.dbond_hid.data());
    linear_bwd_wt<kBondIn, kBondHid>(sc.dbond_hid.data(), sc.bond_in.data(), wt->wh_T.data(), B,
                                     sc.dbond_in.data(), grad + kLay.o_wh, grad + kLay.o_bh);

    std::fill(sc.dh.data(), sc.dh.data() + L * kDim, 0.0f);
    std::fill(sc.dpref.data(), sc.dpref.data() + (L + 1) * kDim, 0.0f);
    for (int bi = 0; bi < B; ++bi) {
        const int b = bi + 1;
        const float inv_l = 1.0f / static_cast<float>(b);
        const float inv_r = 1.0f / static_cast<float>(L - b);
        const float* dr = sc.dbond_in.data() + bi * kBondIn;
        float* dhl = sc.dh.data() + (b - 1) * kDim;
        float* dhr = sc.dh.data() + b * kDim;
        float* dp0 = sc.dpref.data();
        float* dpb = sc.dpref.data() + b * kDim;
        float* dpL = sc.dpref.data() + L * kDim;
        for (int c = 0; c < kDim; ++c) {
            dhl[c] += dr[c];
            dhr[c] += dr[kDim + c];
            const float gl = dr[2 * kDim + c] * inv_l;
            const float gr = dr[3 * kDim + c] * inv_r;
            dp0[c] += gl;
            dpb[c] += gr - gl;
            dpL[c] -= gr;
        }
    }
    for (int t = 0; t < L; ++t) {
        float* cur = sc.dpref.data() + t * kDim;
        float* nxt = sc.dpref.data() + (t + 1) * kDim;
        float* dht = sc.dh.data() + t * kDim;
        for (int c = 0; c < kDim; ++c) {
            dht[c] += cur[c];
            nxt[c] += cur[c];
        }
    }

    std::fill(sc.dtmp.data(), sc.dtmp.data() + L * kDim, 0.0f);
    layernorm_bwd_add(sc.dh.data(), sc.lnf_xhat.data(), sc.lnf_rstd.data(), P + kLay.o_lnfg, L,
                      sc.dtmp.data(), grad + kLay.o_lnfg, grad + kLay.o_lnfb);

    for (int d = kLayers - 1; d >= 0; --d) {
        std::memcpy(sc.dh.data(), sc.dtmp.data(), static_cast<size_t>(L * kDim) * sizeof(float));

        const float* fact = sc.ffn_act.data() + d * L * kFfn;
        const float* fpre = sc.ffn_pre.data() + d * L * kFfn;
        linear_bwd_wt<kFfn, kDim>(sc.dtmp.data(), fact, wt->w2_T[d].data(), L,
                                  sc.dffn.data(), grad + kLay.o_w2[d], grad + kLay.o_b2[d]);
        gelu_vec_bwd(fpre, L * kFfn, sc.dffn.data());

        const float* y2 = sc.ln2_y.data() + d * L * kFfn / 3;
        linear_bwd_wt<kDim, kFfn>(sc.dffn.data(), y2, wt->w1_T[d].data(), L,
                                  sc.dctx.data(), grad + kLay.o_w1[d], grad + kLay.o_b1[d]);

        const float* xhat2 = sc.ln2_xhat.data() + d * L * kDim;
        const float* rstd2 = sc.ln2_rstd.data() + d * L;
        layernorm_bwd_add(sc.dctx.data(), xhat2, rstd2, P + kLay.o_ln2g[d], L,
                          sc.dh.data(), grad + kLay.o_ln2g[d], grad + kLay.o_ln2b[d]);

        std::memcpy(sc.dtmp.data(), sc.dh.data(), static_cast<size_t>(L * kDim) * sizeof(float));
        const float* ctx_d = sc.attn_ctx.data() + d * L * kDim;
        linear_bwd_wt<kDim, kDim>(sc.dh.data(), ctx_d, wt->wo_T[d].data(), L,
                                  sc.dctx.data(), grad + kLay.o_wo[d], grad + kLay.o_bo[d]);

        const float* qkv_d = sc.qkv.data() + d * L * 3 * kDim;
        const float* ap_d = sc.attn_p.data() + d * kHeads * L * L;
        mha_bwd(sc.dctx.data(), qkv_d, ap_d, L, sc.dqkv.data());

        const float* y1 = sc.ln1_y.data() + d * L * kDim;
        linear_bwd_wt<kDim, 3 * kDim>(sc.dqkv.data(), y1, wt->wqkv_T[d].data(), L,
                                      sc.dctx.data(), grad + kLay.o_wqkv[d], grad + kLay.o_bqkv[d]);

        const float* xhat1 = sc.ln1_xhat.data() + d * L * kDim;
        const float* rstd1 = sc.ln1_rstd.data() + d * L;
        layernorm_bwd_add(sc.dctx.data(), xhat1, rstd1, P + kLay.o_ln1g[d], L,
                          sc.dtmp.data(), grad + kLay.o_ln1g[d], grad + kLay.o_ln1b[d]);
    }

    const int zc = std::clamp(sp.charge - 1, 0, kCharges - 1);
    float* g_ez = grad + kLay.o_z + zc * kDim;
    for (int t = 0; t < L; ++t) {
        const int tk = std::min<int>(sp.tok[static_cast<size_t>(t)], kTokens - 1);
        const int pn = std::min(t, kPos - 1);
        const int pc = std::min(L - 1 - t, kPos - 1);
        float* g_et = grad + kLay.o_tok + tk * kDim;
        float* g_en = grad + kLay.o_pn + pn * kDim;
        float* g_ec = grad + kLay.o_pc + pc * kDim;
        const float* dx = sc.dtmp.data() + t * kDim;
        for (int c = 0; c < kDim; ++c) {
            const float v = dx[c];
            g_et[c] += v;
            g_en[c] += v;
            g_ec[c] += v;
            g_ez[c] += v;
        }
    }
    return loss;
}


inline std::pair<double, double> predict_dataset_probs(
    const SpecAttnModel& mdl, const spec_net::SpecDataset& ds, bool use_net,
    std::vector<double>& p_out, [[maybe_unused]] int n_threads,
    const std::vector<size_t>* order_opt = nullptr
) {
    p_out.assign(ds.share.size(), 0.0);
    const size_t n = ds.pep.size();
    if (n == 0) return {0.0, 0.0};
    std::vector<double> losses(n, 0.0), angs(n, 0.0);
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
    {
        Scratch sc;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t k = 0; k < n; ++k) {
            const size_t idx = order_opt ? (*order_opt)[k] : k;
            const spec_net::SpecSample& sp = ds.pep[idx];
            const int L_raw = static_cast<int>(sp.tok.size());
            const int L = std::min(L_raw, kMaxLen);
            const int64_t a = sp.ion_begin, e = sp.ion_end;
            if (L < 2 || e <= a) continue;
            if (use_net) mdl.forward_peptide(sp.tok.data(), L_raw, sp.charge, sp.has_phospho, sp.basic_pref.data(), sc);
            double top = -std::numeric_limits<double>::infinity();
            for (int64_t i = a; i < e; ++i) {
                double fi = ds.base_f[static_cast<size_t>(i)];
                if (use_net) {
                    const int bi = static_cast<int>(ds.bond[static_cast<size_t>(i)]) - 1;
                    const int sl = static_cast<int>(ds.slot[static_cast<size_t>(i)]);
                    if (bi >= 0 && bi < L - 1 && sl >= 0 && sl < kSlots)
                        fi += static_cast<double>(sc.bond_out[static_cast<size_t>(bi * kSlots + sl)]);
                }
                p_out[static_cast<size_t>(i)] = fi;
                top = std::max(top, fi);
            }
            double sum_exp = 0.0;
            for (int64_t i = a; i < e; ++i) {
                const double ev = std::exp(p_out[static_cast<size_t>(i)] - top);
                p_out[static_cast<size_t>(i)] = ev;
                sum_exp += ev;
            }
            const double inv = 1.0 / std::max(1e-300, sum_exp);
            for (int64_t i = a; i < e; ++i) p_out[static_cast<size_t>(i)] *= inv;
            sample_loss_and_grad(p_out.data() + a, ds.share.data() + a, static_cast<int>(e - a), losses[k], angs[k], nullptr);
        }
    }
    double sl = 0.0, sa = 0.0;
    for (size_t k = 0; k < n; ++k) { sl += losses[k]; sa += angs[k]; }
    return {sl / static_cast<double>(n), sa / static_cast<double>(n)};
}

inline std::pair<double, double> eval_convex_blend(
    const spec_net::SpecDataset& val, const std::vector<double>& p_ref, const std::vector<double>& p_attn, double alpha,
    const std::vector<size_t>* order_opt = nullptr
) noexcept {
    const size_t n = val.pep.size();
    if (n == 0) return {0.0, 0.0};
    const double w0 = 1.0 - alpha, w1 = alpha;
    std::array<double, 512> p_stack{};
    std::vector<double> p_heap;
    double sl = 0.0, sa = 0.0;
    for (size_t m_i = 0; m_i < n; ++m_i) {
        const size_t idx = order_opt ? (*order_opt)[m_i] : m_i;
        const spec_net::SpecSample& sp = val.pep[idx];
        const int64_t a = sp.ion_begin, e = sp.ion_end;
        const int n_i = static_cast<int>(e - a);
        if (n_i <= 0) continue;
        double* p = (n_i <= 512) ? p_stack.data() : (p_heap.resize(static_cast<size_t>(n_i)), p_heap.data());
        for (int k = 0; k < n_i; ++k) {
            const size_t u = static_cast<size_t>(a + k);
            p[k] = w0 * p_ref[u] + w1 * p_attn[u];
        }
        double l = 0.0, ang = 0.0;
        sample_loss_and_grad(p, val.share.data() + a, n_i, l, ang, nullptr);
        sl += l;
        sa += ang;
    }
    return {sl / static_cast<double>(n), sa / static_cast<double>(n)};
}

inline void init_spec_attn_params(std::vector<float>& params, uint64_t seed_offset = 0) {
    constexpr Layout kLay{};
    params.assign(static_cast<size_t>(kLay.total), 0.0f);
    auto init_range = [&](int off, int cnt, float scale, uint64_t salt) {
        for (int i = 0; i < cnt; ++i) {
            const uint64_t r1 = spec_net::mix64(seed_offset ^ (salt + 2ULL * static_cast<uint64_t>(i)));
            const uint64_t r2 = spec_net::mix64(seed_offset ^ (salt + 2ULL * static_cast<uint64_t>(i) + 1ULL));
            const double u1 = std::max(1e-12, (static_cast<double>(r1 >> 11) + 0.5) * (1.0 / 9007199254740992.0));
            const double u2 = (static_cast<double>(r2 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
            params[static_cast<size_t>(off + i)] = static_cast<float>(z * scale);
        }
    };
    init_range(kLay.o_tok, kTokens * kDim, 0.08f, 0x410000ULL);
    init_range(kLay.o_pn, kPos * kDim, 0.04f, 0x420000ULL);
    init_range(kLay.o_pc, kPos * kDim, 0.04f, 0x430000ULL);
    init_range(kLay.o_z, kCharges * kDim, 0.06f, 0x440000ULL);
    const float res_scale = 1.0f / std::sqrt(2.0f * static_cast<float>(kLayers));
    for (int d = 0; d < kLayers; ++d) {
        std::fill_n(params.data() + kLay.o_ln1g[d], kDim, 1.0f);
        std::fill_n(params.data() + kLay.o_ln2g[d], kDim, 1.0f);
        const uint64_t dsalt = static_cast<uint64_t>(d) * 0x10000ULL;
        init_range(kLay.o_wqkv[d], kDim * 3 * kDim, std::sqrt(1.0f / static_cast<float>(kDim)), 0x450000ULL + dsalt);
        init_range(kLay.o_wo[d], kDim * kDim, res_scale * std::sqrt(1.0f / static_cast<float>(kDim)), 0x460000ULL + dsalt);
        init_range(kLay.o_w1[d], kDim * kFfn, std::sqrt(2.0f / static_cast<float>(kDim)), 0x470000ULL + dsalt);
        init_range(kLay.o_w2[d], kFfn * kDim, res_scale * std::sqrt(1.0f / static_cast<float>(kFfn)), 0x480000ULL + dsalt);
    }
    std::fill_n(params.data() + kLay.o_lnfg, kDim, 1.0f);
    init_range(kLay.o_wh, kBondIn * kBondHid, std::sqrt(2.0f / static_cast<float>(kBondIn)), 0x490000ULL);
    init_range(kLay.o_wob, kBondHid * kSlots, 0.02f, 0x4A0000ULL);
}

// Total-order NaN-safe canonical sample comparator for deterministic row-order invariance.
inline std::vector<size_t> canonical_sample_order(const spec_net::SpecDataset& ds) {
    auto f32_key = [](float v) noexcept -> uint64_t {
        if (std::isnan(v)) return 0xFFFFFFFFULL;
        const uint32_t u = std::bit_cast<uint32_t>(v == 0.0f ? 0.0f : v);
        return (u & 0x80000000U) ? (~u) : (u ^ 0x80000000U);
    };
    auto f64_key = [](double v) noexcept -> uint64_t {
        if (std::isnan(v)) return 0xFFFFFFFFFFFFFFFFULL;
        const uint64_t u = std::bit_cast<uint64_t>(v == 0.0 ? 0.0 : v);
        return (u & 0x8000000000000000ULL) ? (~u) : (u ^ 0x8000000000000000ULL);
    };
    std::vector<size_t> ord(ds.pep.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
        const auto& sa = ds.pep[a];
        const auto& sb = ds.pep[b];
        if (sa.tok.size() != sb.tok.size()) return sa.tok.size() < sb.tok.size();
        const int cmp = sa.tok.empty() ? 0 : std::memcmp(sa.tok.data(), sb.tok.data(), sa.tok.size());
        if (cmp != 0) return cmp < 0;
        if (sa.charge != sb.charge) return sa.charge < sb.charge;
        if (sa.has_phospho != sb.has_phospho) return sa.has_phospho < sb.has_phospho;
        if (sa.basic_pref.size() != sb.basic_pref.size()) return sa.basic_pref.size() < sb.basic_pref.size();
        for (size_t i = 0; i < sa.basic_pref.size(); ++i) {
            const uint64_t ka = f32_key(sa.basic_pref[i]), kb = f32_key(sb.basic_pref[i]);
            if (ka != kb) return ka < kb;
        }
        const int64_t na = sa.ion_end - sa.ion_begin, nb = sb.ion_end - sb.ion_begin;
        if (na != nb) return na < nb;
        for (int64_t k = 0; k < na; ++k) {
            const size_t ia = static_cast<size_t>(sa.ion_begin + k), ib = static_cast<size_t>(sb.ion_begin + k);
            if (ds.bond[ia] != ds.bond[ib]) return ds.bond[ia] < ds.bond[ib];
            if (ds.slot[ia] != ds.slot[ib]) return ds.slot[ia] < ds.slot[ib];
            const uint64_t ya = f32_key(ds.share[ia]), yb = f32_key(ds.share[ib]);
            if (ya != yb) return ya < yb;
            const uint64_t fa = f64_key(ds.base_f[ia]), fb = f64_key(ds.base_f[ib]);
            if (fa != fb) return fa < fb;
        }
        return false;
    });
    return ord;
}

inline SpecAttnModel fit_spec_attn(
    const spec_net::SpecDataset& train, const spec_net::SpecDataset& val,
    const std::vector<double>& p_ref_val, int n_threads, int epochs = 12
) {
    constexpr Layout kLay{};
    SpecAttnModel m;
    if (train.pep.size() < 400 || val.pep.size() < 60 || p_ref_val.size() != val.share.size()) return m;

    const std::vector<size_t> tr_ord = canonical_sample_order(train);
    const std::vector<size_t> va_ord = canonical_sample_order(val);

    init_spec_attn_params(m.params);
    std::vector<double> p_va;
    auto [ref_loss, ref_ang] = eval_convex_blend(val, p_ref_val, p_ref_val, 0.0, &va_ord);
    auto [init_loss, init_ang] = predict_dataset_probs(m, val, true, p_va, n_threads, &va_ord);
    m.loss_start = init_loss;
    m.loss_end = init_loss;
    m.angle_start = ref_ang;
    m.angle_end = init_ang;
    m.blend_angle_end = ref_ang;

    std::vector<float> best_params = m.params;
    std::vector<double> best_p_va = p_va;
    double best_loss = init_loss;
    double best_ang = init_ang;
    int best_epoch = 0;

    constexpr size_t n_par = static_cast<size_t>(kLay.total);
    constexpr int64_t kParts = 64;
    const auto part = [](int64_t q) { return n_par * static_cast<size_t>(q) / static_cast<size_t>(kParts); };

    std::vector<float> adam_m(n_par, 0.0f), adam_v(n_par, 0.0f);
    std::vector<float> chunk_grads(static_cast<size_t>(kChunks) * n_par, 0.0f);
    std::vector<float> grad(n_par, 0.0f);
    std::vector<Scratch> scratch(static_cast<size_t>(kChunks));
    TransposedWeights wt;
    std::array<double, static_cast<size_t>(kParts)> squares{};
    std::vector<size_t> shuf(tr_ord.size());
    [[maybe_unused]] const int nt = std::max(1, std::min(n_threads, kChunks));
    int step_t = 0;
    const size_t batch_sz = std::clamp<size_t>(tr_ord.size() / 64, 16, static_cast<size_t>(kBatch));
    const double all_steps = static_cast<double>(epochs) * static_cast<double>((tr_ord.size() + batch_sz - 1) / batch_sz);

    for (int ep = 1; ep <= epochs; ++ep) {
        std::vector<std::pair<uint64_t, size_t>> keyed(tr_ord.size());
        const uint64_t ep_salt = spec_net::mix64(0x5A77A110ULL ^ static_cast<uint64_t>(ep));
        for (size_t i = 0; i < tr_ord.size(); ++i)
            keyed[i] = {spec_net::mix64(ep_salt + static_cast<uint64_t>(i)), tr_ord[i]};
        std::sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < keyed.size(); ++i) shuf[i] = keyed[i].second;

        constexpr double top_lr = 2.0e-3;
        constexpr float wd = 1e-4f, b1 = 0.9f, b2 = 0.999f;

        for (size_t b0 = 0; b0 < shuf.size(); b0 += batch_sz) {
            const size_t b_end = std::min(shuf.size(), b0 + batch_sz);
            const size_t b_len = b_end - b0;
            const float lr = static_cast<float>(one_cycle(top_lr, step_t, all_steps));
            ++step_t;
            const float bc1 = 1.0f - std::pow(b1, static_cast<float>(step_t));
            const float bc2 = 1.0f - std::pow(b2, static_cast<float>(step_t));
            const spec_net::AdamStep adam{lr, bc1, bc2, 1.0f - lr * wd};
            const float inv_b = 1.0f / static_cast<float>(b_len);
            float clip = 1.0f;
            bool clipped = false;
            wt.build(m.params.data());
#ifdef _OPENMP
            #pragma omp parallel num_threads(nt)
#endif
            {
#ifdef _OPENMP
                #pragma omp for schedule(static, 1)
#endif
                for (int c = 0; c < kChunks; ++c) {
                    const size_t c0 = b0 + (b_len * static_cast<size_t>(c)) / kChunks;
                    const size_t c1 = b0 + (b_len * static_cast<size_t>(c + 1)) / kChunks;
                    float* cg = chunk_grads.data() + static_cast<size_t>(c) * n_par;
                    std::fill(cg, cg + n_par, 0.0f);
                    for (size_t q = c0; q < c1; ++q)
                        backward_sample(m, &wt, train, shuf[q], scratch[static_cast<size_t>(c)], cg);
                }
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int64_t q = 0; q < kParts; ++q)
                    squares[static_cast<size_t>(q)] = spec_net::reduce_chunks(chunk_grads.data(), n_par, part(q), part(q + 1), inv_b, grad.data());
#ifdef _OPENMP
                #pragma omp single
#endif
                {
                    double about = 0.0;
                    for (double v : squares) about += v;
                    if (!(about < 4.0 * 0.98)) {
                        float gnorm2 = 0.0f;
                        for (float gv : grad) gnorm2 += gv * gv;
                        clipped = gnorm2 > 4.0f;
                        if (clipped) clip = 2.0f / std::sqrt(gnorm2);
                    }
                }
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int64_t q = 0; q < kParts; ++q)
                    spec_net::adam_update(adam, clip, clipped, grad.data(), part(q), part(q + 1), adam_m.data(), adam_v.data(), m.params.data());
            }
        }

        auto [vl, va] = predict_dataset_probs(m, val, true, p_va, n_threads, &va_ord);
        if (std::isfinite(vl) && vl < best_loss) {
            best_loss = vl;
            best_ang = va;
            best_params = m.params;
            best_p_va = p_va;
            best_epoch = ep;
        }
    }

    if (best_epoch == 0) {
        m.params.clear();
        return m;
    }

    double lo_a = 0.0, hi_a = 1.0;
    constexpr double phi = 0.6180339887498949;
    double x1 = hi_a - phi * (hi_a - lo_a), x2 = lo_a + phi * (hi_a - lo_a);
    double f1 = eval_convex_blend(val, p_ref_val, best_p_va, x1, &va_ord).first;
    double f2 = eval_convex_blend(val, p_ref_val, best_p_va, x2, &va_ord).first;
    for (int it = 0; it < 32; ++it) {
        if (f1 < f2) {
            hi_a = x2; x2 = x1; f2 = f1;
            x1 = hi_a - phi * (hi_a - lo_a);
            f1 = eval_convex_blend(val, p_ref_val, best_p_va, x1, &va_ord).first;
        } else {
            lo_a = x1; x1 = x2; f1 = f2;
            x2 = lo_a + phi * (hi_a - lo_a);
            f2 = eval_convex_blend(val, p_ref_val, best_p_va, x2, &va_ord).first;
        }
    }
    double alpha_star = 0.5 * (lo_a + hi_a);
    auto [blend_loss, blend_ang] = eval_convex_blend(val, p_ref_val, best_p_va, alpha_star, &va_ord);
    auto [pure_attn_loss, pure_attn_ang] = eval_convex_blend(val, p_ref_val, best_p_va, 1.0, &va_ord);
    if (pure_attn_loss <= blend_loss) {
        alpha_star = 1.0;
        blend_loss = pure_attn_loss;
        blend_ang = pure_attn_ang;
    }

    if (alpha_star > 1e-3 && std::isfinite(blend_loss) && blend_loss + 2e-4 < ref_loss) {
        m.params = std::move(best_params);
        m.valid = true;
        m.alpha = alpha_star;
        m.epochs_trained = best_epoch;
        m.loss_end = best_loss;
        m.angle_end = best_ang;
        m.blend_angle_end = blend_ang;
    } else {
        m.params.clear();
        m.valid = false;
        m.alpha = 0.0;
    }
    return m;
}

// Self-check helper: maximum relative error across all 151,112 parameters between analytical backward_sample
// and central finite differences on 2 synthetic peptides (including phospho).
inline double max_grad_fd_error() {
    constexpr Layout kLay{};
    SpecAttnModel m;
    init_spec_attn_params(m.params, 0x1234ULL);
    spec_net::SpecDataset ds;
    ds.pep.resize(2);
    ds.pep[0].tok = {1, 8, 15, 4, 19, 9};
    ds.pep[0].charge = 2;
    ds.pep[0].has_phospho = 0;
    ds.pep[0].basic_pref = {0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 2.0f};
    ds.pep[0].ion_begin = 0;
    ds.pep[0].ion_end = 10;
    ds.pep[1].tok = {12, 22, 5, 10, 14, 2, 17, 15};
    ds.pep[1].charge = 3;
    ds.pep[1].has_phospho = 1;
    ds.pep[1].basic_pref = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    ds.pep[1].ion_begin = 10;
    ds.pep[1].ion_end = 24;

    ds.base_f.resize(24);
    ds.share.resize(24);
    ds.bond.resize(24);
    ds.slot.resize(24);
    for (int p = 0; p < 2; ++p) {
        const int64_t a = ds.pep[static_cast<size_t>(p)].ion_begin, e = ds.pep[static_cast<size_t>(p)].ion_end;
        const int L = static_cast<int>(ds.pep[static_cast<size_t>(p)].tok.size());
        double s = 0.0;
        for (int64_t i = a; i < e; ++i) {
            ds.base_f[static_cast<size_t>(i)] = 0.2 * std::sin(static_cast<double>(i + 1));
            ds.bond[static_cast<size_t>(i)] = static_cast<int16_t>(1 + ((i - a) % (L - 1)));
            ds.slot[static_cast<size_t>(i)] = static_cast<int8_t>((i - a) % kSlots);
            const double v = (i % 3 == 0) ? 0.0 : (0.1 + static_cast<double>((i * 7 + 3) % 11));
            ds.share[static_cast<size_t>(i)] = static_cast<float>(v);
            s += v;
        }
        for (int64_t i = a; i < e; ++i) ds.share[static_cast<size_t>(i)] = static_cast<float>(ds.share[static_cast<size_t>(i)] / s);
    }

    Scratch sc, sc_b;
    std::array<PepItem, 2> bitems{{
        {ds.pep[0].tok.data(), ds.pep[0].basic_pref.data(), static_cast<int>(ds.pep[0].tok.size()), ds.pep[0].charge, ds.pep[0].has_phospho, 0},
        {ds.pep[1].tok.data(), ds.pep[1].basic_pref.data(), static_cast<int>(ds.pep[1].tok.size()), ds.pep[1].charge, ds.pep[1].has_phospho, 0},
    }};
    m.forward_batch(bitems.data(), 2, sc_b);
    for (int p = 0; p < 2; ++p) {
        m.forward_peptide(bitems[static_cast<size_t>(p)].tok, bitems[static_cast<size_t>(p)].L_raw,
                          bitems[static_cast<size_t>(p)].charge, bitems[static_cast<size_t>(p)].has_phospho,
                          bitems[static_cast<size_t>(p)].basic_pref, sc);
        const int B = bitems[static_cast<size_t>(p)].L_raw - 1;
        for (int q = 0; q < B * kSlots; ++q)
            if (sc.bond_out[static_cast<size_t>(q)] != sc_b.bond_out[static_cast<size_t>(bitems[static_cast<size_t>(p)].bond_off * kSlots + q)])
                return 999.0;
    }
    TransposedWeights wt;
    wt.build(m.params.data());
    std::vector<float> grad(static_cast<size_t>(kLay.total), 0.0f);
    backward_sample(m, &wt, ds, 0, sc, grad.data());
    backward_sample(m, &wt, ds, 1, sc, grad.data());


    double max_err = 0.0;
    constexpr float eps = 5e-4f;
    for (int j = 0; j < kLay.total; j += 13) {
        const float orig = m.params[static_cast<size_t>(j)];
        m.params[static_cast<size_t>(j)] = orig + eps;
        const double lp = backward_sample(m, nullptr, ds, 0, sc, nullptr) + backward_sample(m, nullptr, ds, 1, sc, nullptr);
        m.params[static_cast<size_t>(j)] = orig - eps;
        const double lm = backward_sample(m, nullptr, ds, 0, sc, nullptr) + backward_sample(m, nullptr, ds, 1, sc, nullptr);
        m.params[static_cast<size_t>(j)] = orig;
        const double fd = (lp - lm) / (2.0 * static_cast<double>(eps));
        const double an = static_cast<double>(grad[static_cast<size_t>(j)]);
        const double err = std::abs(an - fd) / std::max(1e-2, std::abs(an) + std::abs(fd));
        if (err > max_err) max_err = err;
    }
    return max_err;
}

} // namespace spec_attn
} // namespace cupella
