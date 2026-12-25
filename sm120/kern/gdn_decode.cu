// SM120 single-request fused GDN decode kernel:
//   causal_conv1d_update (W=4, SiLU) + Q/K L2-norm + FP32 Gated Delta Rule
//   recurrence (1..8 speculative tokens) + Gated RMSNorm (sigmoid / SiLU)
//
// Architecture (Qwen4Exp: H=16, HV=32, K=128, V=128, W=4):
//   - Cluster-cooperative 1-wave launch:
//       G = HV / H in {1, 2}, ClusterX = 4 * G (8 CTAs/cluster for G=2 -> 16*8 = 128 CTAs).
//     Each cluster owns 1 key head `i_h` and all G of its value heads (`i_hv = i_h*G + sub_h`),
//     partitioning each value head's V=128 rows across 4 CTAs (32 V-rows/CTA, 256 threads/CTA).
//   - Zero conv_state data race & zero HBM round-trip for post-conv Q/K/V:
//       Rank 0 convolves & L2-normalizes Q[i_h] and updates conv_state[Q[i_h]];
//       Rank 1 convolves & L2-normalizes K[i_h] and updates conv_state[K[i_h]];
//       Every rank convolves its own 32 V-channels and updates conv_state[V];
//       Normalized Q/K are broadcast to all cluster ranks via SM120 DSMEM.
//   - Zero global sum_sq buffer & zero second launch for Gated RMSNorm:
//       Each CTA reduces its 32 V-rows' sum-of-squares, exchanges the 4 partials
//       across its 4 sibling V-slice ranks via DSMEM, and writes gated-RMSNorm
//       directly to `core_attn_out`.
//   - Programmatic Dependent Launch (PDL) overlap:
//       Loads the full 2.1 MB FP32 recurrent state S[src], conv_state history,
//       conv weights, A_log, dt_bias, and norm_weight BEFORE `pdl_wait()` while
//       the preceding `compact_single (12288, 2048)` projection finishes its tail wave.
//       Optionally triggers `pdl_trigger()` immediately after `core_attn_out` is
//       written and defers the final token's speculative state store S[dst_{T-1}]
//       so the downstream `out_proj` (`quant64`) overlaps with the final 2.1 MB write.
//   - L2 Cache Protection:
//       Streams FP32 recurrent state loads and speculative writes with PTX
//       `L2::evict_first` cache hints so 440 MB/step of state traffic does not
//       evict hot weights/KV/MTP from SM120's 96 MB L2 cache.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include "pdl.cuh"

namespace cg = cooperative_groups;

namespace {

using bf16 = __nv_bfloat16;

constexpr int MAX_T = 8;
constexpr int HEAD_K = 128;
constexpr int HEAD_V = 128;
constexpr int V_SLICE = 32;

#define FI __device__ __forceinline__

FI uint64_t l2_evict_first() {
    uint64_t pol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

template <bool EVICT>
FI float4 ld_f4_state(const float* p, uint64_t pol) {
    if constexpr (EVICT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        float4 v;
        asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "l"(p), "l"(pol)
                     : "memory");
        return v;
#else
        return *reinterpret_cast<const float4*>(p);
#endif
    } else {
        return *reinterpret_cast<const float4*>(p);
    }
}

template <bool EVICT>
FI void st_f4_state(float* p, float4 v, uint64_t pol) {
    if constexpr (EVICT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                     :
                     : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol)
                     : "memory");
#else
        *reinterpret_cast<float4*>(p) = v;
#endif
    } else {
        *reinterpret_cast<float4*>(p) = v;
    }
}

FI float load_scalar(const void* ptr, int idx, int is_fp32) {
    if (is_fp32) {
        return static_cast<const float*>(ptr)[idx];
    }
    return __bfloat162float(static_cast<const bf16*>(ptr)[idx]);
}

FI float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

FI float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

FI float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v += __shfl_xor_sync(~0u, v, d);
    }
    return v;
}

struct alignas(16) GdnSmem {
    float q_loc[MAX_T][HEAD_K];    // 4096 B: rank 0 produces Q_norm; copied to all ranks
    float k_loc[MAX_T][HEAD_K];    // 4096 B: rank 1 produces K_norm; copied to all ranks
    float v_sm[MAX_T][V_SLICE];    // 1024 B: convolved V for this CTA's 32 rows
    float o_sm[MAX_T][V_SLICE];    // 1024 B: bf16-rounded recurrence output
    float nw[V_SLICE];             //  128 B: norm_weight[v_base .. v_base+31]
    float partial_ss[MAX_T];       //   32 B: partial sum of squares over V_SLICE
    float decay_sm[MAX_T];         //   32 B: per-token decay exp(-exp(A_log) * softplus(a + dt_bias))
    float beta_sm[MAX_T];          //   32 B: per-token sigmoid(b)
};

template <int G, bool EVICT>
__global__ __launch_bounds__(256, 2)
void gdn_decode_fused_kernel(
    int num_k_heads,
    int num_v_heads,
    int num_slots,
    int gate_is_sigmoid,
    int dt_bias_is_fp32,
    int norm_w_is_fp32,
    int silu_conv,
    int enable_pdl,
    int defer_last_store,
    float scale,
    float norm_eps,
    const bf16* __restrict__ mixed_qkv,
    const bf16* __restrict__ conv_w,
    const bf16* __restrict__ conv_bias,
    bf16* __restrict__ conv_state,
    const bf16* __restrict__ a_ptr,
    const bf16* __restrict__ b_ptr,
    const float* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ num_accepted_tokens,
    float* __restrict__ ssm_state,
    const bf16* __restrict__ output_gate,
    const void* __restrict__ norm_weight,
    bf16* __restrict__ core_attn_out,
    int64_t stride_qkv_row,
    int64_t stride_conv_slot,
    int64_t stride_conv_dim,
    int64_t stride_conv_tok,
    int64_t stride_a_row,
    int64_t stride_b_row,
    int64_t stride_state_slot,
    int64_t stride_z_row,
    int64_t stride_out_row
) {
    constexpr int CLUSTER = G * 4;
    auto cluster = cg::this_cluster();
    const int rank = static_cast<int>(cluster.block_rank());
    const int i_h = static_cast<int>(blockIdx.x) / CLUSTER;
    const int sub_h = rank >> 2;
    const int i_hv = i_h * G + sub_h;
    const int iv = rank & 3;
    const int v_base = iv * V_SLICE;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = tid >> 3;        // 0..31 V-row within this CTA's V_SLICE
    const int k_grp = tid & 7;     // 0..7 group along K=128
    const int k4 = k_grp * 4;      // 0, 4, ..., 28

    __shared__ GdnSmem sm;

    // ------------------------------------------------------------------
    // Phase 0 (BEFORE pdl_wait): metadata + prefetch S[src], conv_state,
    // conv weights, A_log, dt_bias, norm_weight while predecessor finishes.
    // ------------------------------------------------------------------
    const int bos = cu_seqlens[0];
    const int eos = cu_seqlens[1];
    const int n_tok = eos - bos;
    if (n_tok <= 0 || n_tok > MAX_T) {
        if (enable_pdl) pdl_trigger();
        return;
    }

    const int conv_slot = state_indices[0];
    const int accepted = num_accepted_tokens[0];
    const int src_slot =
        (accepted > 0 && accepted <= num_slots) ? state_indices[accepted - 1] : 0;
    const int conv_off = (accepted > 0) ? (accepted - 1) : 0;

    int dst_slots[MAX_T];
    #pragma unroll
    for (int q = 0; q < MAX_T; ++q) {
        dst_slots[q] = (q < n_tok && q < num_slots) ? state_indices[q] : 0;
    }

    const uint64_t pol_ef = l2_evict_first();

    // Prefetch 2.1 MB FP32 recurrent state S[src] directly into registers!
    float4 s[4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}
    };
    if (src_slot > 0) {
        const float* S_src = ssm_state
            + static_cast<int64_t>(src_slot) * stride_state_slot
            + static_cast<int64_t>(i_hv) * (HEAD_V * HEAD_K)
            + static_cast<int64_t>(v_base + r) * HEAD_K
            + k4;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s[n] = ld_f4_state<EVICT>(S_src + n * 32, pol_ef);
        }
    }

    // Determine the single conv1d channel owned by this thread (if any):
    //   tid in [0, 32)                 -> V channel (all ranks)
    //   tid in [128, 256) && rank == 0 -> Q channel (rank 0 only)
    //   tid in [128, 256) && rank == 1 -> K channel (rank 1 only)
    int conv_ch = -1;
    if (tid < V_SLICE) {
        conv_ch = 2 * num_k_heads * HEAD_K + i_hv * HEAD_V + v_base + tid;
    } else if (tid >= 128 && rank == 0) {
        conv_ch = i_h * HEAD_K + (tid - 128);
    } else if (tid >= 128 && rank == 1) {
        conv_ch = num_k_heads * HEAD_K + i_h * HEAD_K + (tid - 128);
    }

    bf16 raw_c0 = __float2bfloat16(0.0f);
    bf16 raw_c1 = __float2bfloat16(0.0f);
    bf16 raw_c2 = __float2bfloat16(0.0f);
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    float cb = 0.0f;
    int64_t c_base = 0;

    if (conv_ch >= 0) {
        const uint2 wpack = *reinterpret_cast<const uint2*>(
            conv_w + static_cast<int64_t>(conv_ch) * 4);
        const bf16* wp = reinterpret_cast<const bf16*>(&wpack);
        w0 = __bfloat162float(wp[0]);
        w1 = __bfloat162float(wp[1]);
        w2 = __bfloat162float(wp[2]);
        w3 = __bfloat162float(wp[3]);
        if (conv_bias != nullptr) {
            cb = __bfloat162float(conv_bias[conv_ch]);
        }
        if (conv_slot > 0) {
            c_base = static_cast<int64_t>(conv_slot) * stride_conv_slot
                   + static_cast<int64_t>(conv_ch) * stride_conv_dim;
            raw_c0 = conv_state[c_base + static_cast<int64_t>(conv_off + 0) * stride_conv_tok];
            raw_c1 = conv_state[c_base + static_cast<int64_t>(conv_off + 1) * stride_conv_tok];
            raw_c2 = conv_state[c_base + static_cast<int64_t>(conv_off + 2) * stride_conv_tok];
        }
    }

    // Prefetch norm_weight[v_base .. v_base+31] into SMEM, and A_log / dt_bias for warp 1.
    if (tid < V_SLICE) {
        sm.nw[tid] = load_scalar(norm_weight, v_base + tid, norm_w_is_fp32);
    }
    float neg_A = 0.0f;
    float dt_b = 0.0f;
    if (warp == 1 && lane < n_tok) {
        neg_A = -expf(A_log[i_hv]);
        dt_b = load_scalar(dt_bias, i_hv, dt_bias_is_fp32);
    }

    // ------------------------------------------------------------------
    // Phase 1: Wait for predecessor (compact_single / in_proj_ba) to finish
    // writing mixed_qkvz and ba.
    // ------------------------------------------------------------------
    if (enable_pdl) pdl_wait();

    // ------------------------------------------------------------------
    // Phase 2: Fused causal_conv1d_update (W=4) + conv_state writeback
    //          + decay/beta computation + Q/K L2-norm.
    // ------------------------------------------------------------------
    if (conv_ch >= 0) {
        float h0 = __bfloat162float(raw_c0);
        float h1 = __bfloat162float(raw_c1);
        float h2 = __bfloat162float(raw_c2);
        #pragma unroll 1
        for (int q = 0; q < n_tok; ++q) {
            const bf16 rx = mixed_qkv[
                static_cast<int64_t>(bos + q) * stride_qkv_row + conv_ch];
            const float xq = __bfloat162float(rx);
            float acc = fmaf(h0, w0, cb);
            acc = fmaf(h1, w1, acc);
            acc = fmaf(h2, w2, acc);
            acc = fmaf(xq, w3, acc);
            if (silu_conv) {
                acc = acc * fast_sigmoid(acc);
            }
            const float y = round_bf16(acc);
            if (tid < V_SLICE) {
                sm.v_sm[q][tid] = y;
            } else if (rank == 0) {
                sm.q_loc[q][tid - 128] = y;
            } else {
                sm.k_loc[q][tid - 128] = y;
            }
            h0 = h1;
            h1 = h2;
            h2 = xq;
            if (conv_slot > 0) {
                conv_state[c_base + static_cast<int64_t>(2 + q) * stride_conv_tok] = rx;
            }
        }
        if (conv_slot > 0) {
            conv_state[c_base + static_cast<int64_t>(0) * stride_conv_tok] = raw_c1;
            conv_state[c_base + static_cast<int64_t>(1) * stride_conv_tok] = raw_c2;
        }
    }

    if (warp == 1 && lane < n_tok) {
        const int64_t row = static_cast<int64_t>(bos + lane);
        const float av = __bfloat162float(a_ptr[row * stride_a_row + i_hv]);
        const float bv = __bfloat162float(b_ptr[row * stride_b_row + i_hv]);
        const float x = av + dt_b;
        const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
        sm.decay_sm[lane] = expf(neg_A * sp);
        sm.beta_sm[lane] = fast_sigmoid(bv);
    }

    __syncthreads();

    // Null / padded SSM slot: zero output and exit cleanly (uniform across all ranks).
    if (src_slot <= 0) {
        if (warp < n_tok) {
            const int64_t row = static_cast<int64_t>(bos + warp);
            core_attn_out[row * stride_out_row + static_cast<int64_t>(i_hv) * HEAD_V + v_base + lane] =
                __float2bfloat16(0.0f);
        }
        __syncthreads();
        if (enable_pdl) pdl_trigger();
        return;
    }

    // L2-normalize Q (rank 0) and K (rank 1): 1 warp per token, all tokens in parallel.
    if ((rank == 0 || rank == 1) && warp < n_tok) {
        float4* buf = reinterpret_cast<float4*>(
            (rank == 0) ? sm.q_loc[warp] : sm.k_loc[warp]);
        float4 v4 = buf[lane];
        float ss = v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w;
        ss = warp_sum(ss);
        float inv = rsqrtf(ss + 1e-6f);
        if (rank == 0) inv *= scale;
        buf[lane] = make_float4(v4.x * inv, v4.y * inv, v4.z * inv, v4.w * inv);
    }

    // ------------------------------------------------------------------
    // Phase 3: Broadcast normalized Q (from rank 0) and K (from rank 1)
    //          to every CTA's local SMEM via DSMEM (<= 1 float4 per thread!).
    // ------------------------------------------------------------------
    cluster.sync();

    const int total_f4 = n_tok * (HEAD_K / 4);
    if (tid < total_f4) {
        if (rank != 0) {
            const float4* rem_q = reinterpret_cast<const float4*>(
                cluster.map_shared_rank(&sm.q_loc[0][0], 0));
            reinterpret_cast<float4*>(&sm.q_loc[0][0])[tid] = rem_q[tid];
        }
        if (rank != 1) {
            const float4* rem_k = reinterpret_cast<const float4*>(
                cluster.map_shared_rank(&sm.k_loc[0][0], 1));
            reinterpret_cast<float4*>(&sm.k_loc[0][0])[tid] = rem_k[tid];
        }
    }

    __syncthreads();

    // ------------------------------------------------------------------
    // Phase 4: FP32 Gated Delta Rule recurrence across tokens 0 .. n_tok-1.
    // ------------------------------------------------------------------
    #pragma unroll 1
    for (int q = 0; q < n_tok; ++q) {
        const float dec = sm.decay_sm[q];
        const float beta = sm.beta_sm[q];
        const float v_val = sm.v_sm[q][r];
        const float* kp = sm.k_loc[q] + k4;
        const float* qp = sm.q_loc[q] + k4;

        const float4 k0 = *reinterpret_cast<const float4*>(kp + 0);
        const float4 k1 = *reinterpret_cast<const float4*>(kp + 32);
        const float4 k2 = *reinterpret_cast<const float4*>(kp + 64);
        const float4 k3 = *reinterpret_cast<const float4*>(kp + 96);

        s[0].x *= dec; s[0].y *= dec; s[0].z *= dec; s[0].w *= dec;
        s[1].x *= dec; s[1].y *= dec; s[1].z *= dec; s[1].w *= dec;
        s[2].x *= dec; s[2].y *= dec; s[2].z *= dec; s[2].w *= dec;
        s[3].x *= dec; s[3].y *= dec; s[3].z *= dec; s[3].w *= dec;

        float d =
            (s[0].x * k0.x + s[0].y * k0.y + s[0].z * k0.z + s[0].w * k0.w) +
            (s[1].x * k1.x + s[1].y * k1.y + s[1].z * k1.z + s[1].w * k1.w) +
            (s[2].x * k2.x + s[2].y * k2.y + s[2].z * k2.z + s[2].w * k2.w) +
            (s[3].x * k3.x + s[3].y * k3.y + s[3].z * k3.z + s[3].w * k3.w);
        d += __shfl_xor_sync(~0u, d, 4);
        d += __shfl_xor_sync(~0u, d, 2);
        d += __shfl_xor_sync(~0u, d, 1);

        const float delta = (v_val - d) * beta;
        s[0].x = fmaf(k0.x, delta, s[0].x); s[0].y = fmaf(k0.y, delta, s[0].y);
        s[0].z = fmaf(k0.z, delta, s[0].z); s[0].w = fmaf(k0.w, delta, s[0].w);
        s[1].x = fmaf(k1.x, delta, s[1].x); s[1].y = fmaf(k1.y, delta, s[1].y);
        s[1].z = fmaf(k1.z, delta, s[1].z); s[1].w = fmaf(k1.w, delta, s[1].w);
        s[2].x = fmaf(k2.x, delta, s[2].x); s[2].y = fmaf(k2.y, delta, s[2].y);
        s[2].z = fmaf(k2.z, delta, s[2].z); s[2].w = fmaf(k2.w, delta, s[2].w);
        s[3].x = fmaf(k3.x, delta, s[3].x); s[3].y = fmaf(k3.y, delta, s[3].y);
        s[3].z = fmaf(k3.z, delta, s[3].z); s[3].w = fmaf(k3.w, delta, s[3].w);

        const float4 q0 = *reinterpret_cast<const float4*>(qp + 0);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 32);
        const float4 q2 = *reinterpret_cast<const float4*>(qp + 64);
        const float4 q3 = *reinterpret_cast<const float4*>(qp + 96);

        float e =
            (s[0].x * q0.x + s[0].y * q0.y + s[0].z * q0.z + s[0].w * q0.w) +
            (s[1].x * q1.x + s[1].y * q1.y + s[1].z * q1.z + s[1].w * q1.w) +
            (s[2].x * q2.x + s[2].y * q2.y + s[2].z * q2.z + s[2].w * q2.w) +
            (s[3].x * q3.x + s[3].y * q3.y + s[3].z * q3.z + s[3].w * q3.w);
        e += __shfl_xor_sync(~0u, e, 4);
        e += __shfl_xor_sync(~0u, e, 2);
        e += __shfl_xor_sync(~0u, e, 1);

        if (k_grp == 0) {
            sm.o_sm[q][r] = round_bf16(e);
        }

        const int dst = dst_slots[q];
        if (dst > 0 && (!defer_last_store || q + 1 < n_tok)) {
            float* S_dst = ssm_state
                + static_cast<int64_t>(dst) * stride_state_slot
                + static_cast<int64_t>(i_hv) * (HEAD_V * HEAD_K)
                + static_cast<int64_t>(v_base + r) * HEAD_K
                + k4;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                st_f4_state<EVICT>(S_dst + n * 32, s[n], pol_ef);
            }
        }
    }

    __syncthreads();

    // ------------------------------------------------------------------
    // Phase 5: Fused Gated RMSNorm via Cluster DSMEM + core_attn_out store.
    // ------------------------------------------------------------------
    if (warp < n_tok) {
        const float ov = sm.o_sm[warp][lane];
        const float pss = warp_sum(ov * ov);
        if (lane == 0) {
            sm.partial_ss[warp] = pss;
        }
    }

    cluster.sync();

    if (warp < n_tok) {
        const int base_rank = sub_h << 2;
        float ss_part = 0.0f;
        if (lane < 4) {
            const float* rem_ss = cluster.map_shared_rank(&sm.partial_ss[0], base_rank + lane);
            ss_part = rem_ss[warp];
        }
        ss_part += __shfl_xor_sync(~0u, ss_part, 1);
        ss_part += __shfl_xor_sync(~0u, ss_part, 2);
        const float total_ss = __shfl_sync(~0u, ss_part, 0);
        const float rstd = rsqrtf(total_ss * (1.0f / static_cast<float>(HEAD_V)) + norm_eps);

        const int64_t row = static_cast<int64_t>(bos + warp);
        const float ov = sm.o_sm[warp][lane];
        const float zv = __bfloat162float(
            output_gate[row * stride_z_row + static_cast<int64_t>(i_hv) * HEAD_V + v_base + lane]);
        const float sig = fast_sigmoid(zv);
        const float gate = gate_is_sigmoid ? sig : (zv * sig);
        const float wv = sm.nw[lane];
        core_attn_out[row * stride_out_row + static_cast<int64_t>(i_hv) * HEAD_V + v_base + lane] =
            __float2bfloat16(ov * rstd * wv * gate);
    }

    // Ensure all sibling DSMEM reads of partial_ss and all core_attn_out stores
    // are complete before triggering PDL / exiting cluster.
    cluster.sync();

    if (enable_pdl) pdl_trigger();

    // Final speculative state write (overlaps with downstream out_proj quant64!).
    if (defer_last_store) {
        const int dst = dst_slots[n_tok - 1];
        if (dst > 0) {
            float* S_dst = ssm_state
                + static_cast<int64_t>(dst) * stride_state_slot
                + static_cast<int64_t>(i_hv) * (HEAD_V * HEAD_K)
                + static_cast<int64_t>(v_base + r) * HEAD_K
                + k4;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                st_f4_state<EVICT>(S_dst + n * 32, s[n], pol_ef);
            }
        }
    }
}

template <int G, bool EVICT>
cudaError_t launch_variant(
    cudaStream_t stream,
    int num_k_heads,
    int num_v_heads,
    int num_slots,
    int gate_is_sigmoid,
    int dt_bias_is_fp32,
    int norm_w_is_fp32,
    int silu_conv,
    int use_pdl,
    int defer_last_store,
    float scale,
    float norm_eps,
    const void* mixed_qkv,
    const void* conv_w,
    const void* conv_bias,
    void* conv_state,
    const void* a_ptr,
    const void* b_ptr,
    const float* A_log,
    const void* dt_bias,
    const int32_t* state_indices,
    const int32_t* cu_seqlens,
    const int32_t* num_accepted_tokens,
    float* ssm_state,
    const void* output_gate,
    const void* norm_weight,
    void* core_attn_out,
    int64_t stride_qkv_row,
    int64_t stride_conv_slot,
    int64_t stride_conv_dim,
    int64_t stride_conv_tok,
    int64_t stride_a_row,
    int64_t stride_b_row,
    int64_t stride_state_slot,
    int64_t stride_z_row,
    int64_t stride_out_row
) {
    constexpr int CLUSTER = G * 4;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(num_k_heads * CLUSTER), 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;

    cudaLaunchAttribute attr[2];
    int nattr = 0;
    attr[nattr].id = cudaLaunchAttributeClusterDimension;
    attr[nattr].val.clusterDim.x = CLUSTER;
    attr[nattr].val.clusterDim.y = 1;
    attr[nattr].val.clusterDim.z = 1;
    ++nattr;
    if (use_pdl) {
        attr[nattr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[nattr].val.programmaticStreamSerializationAllowed = 1;
        ++nattr;
    }
    cfg.attrs = attr;
    cfg.numAttrs = nattr;

    return cudaLaunchKernelEx(
        &cfg,
        gdn_decode_fused_kernel<G, EVICT>,
        num_k_heads,
        num_v_heads,
        num_slots,
        gate_is_sigmoid,
        dt_bias_is_fp32,
        norm_w_is_fp32,
        silu_conv,
        use_pdl,
        use_pdl ? defer_last_store : 0,
        scale,
        norm_eps,
        static_cast<const bf16*>(mixed_qkv),
        static_cast<const bf16*>(conv_w),
        static_cast<const bf16*>(conv_bias),
        static_cast<bf16*>(conv_state),
        static_cast<const bf16*>(a_ptr),
        static_cast<const bf16*>(b_ptr),
        A_log,
        dt_bias,
        state_indices,
        cu_seqlens,
        num_accepted_tokens,
        ssm_state,
        static_cast<const bf16*>(output_gate),
        norm_weight,
        static_cast<bf16*>(core_attn_out),
        stride_qkv_row,
        stride_conv_slot,
        stride_conv_dim,
        stride_conv_tok,
        stride_a_row,
        stride_b_row,
        stride_state_slot,
        stride_z_row,
        stride_out_row
    );
}

}  // namespace

extern "C" int gdn_decode_fused(
    cudaStream_t stream,
    int num_k_heads,
    int num_v_heads,
    int num_slots,
    int gate_is_sigmoid,
    int dt_bias_is_fp32,
    int norm_w_is_fp32,
    int silu_conv,
    int enable_pdl,
    int evict_state,
    int defer_last_store,
    float scale,
    float norm_eps,
    const void* mixed_qkv,
    const void* conv_w,
    const void* conv_bias,
    void* conv_state,
    const void* a_ptr,
    const void* b_ptr,
    const float* A_log,
    const void* dt_bias,
    const int32_t* state_indices,
    const int32_t* cu_seqlens,
    const int32_t* num_accepted_tokens,
    float* ssm_state,
    const void* output_gate,
    const void* norm_weight,
    void* core_attn_out,
    int64_t stride_qkv_row,
    int64_t stride_conv_slot,
    int64_t stride_conv_dim,
    int64_t stride_conv_tok,
    int64_t stride_a_row,
    int64_t stride_b_row,
    int64_t stride_state_slot,
    int64_t stride_z_row,
    int64_t stride_out_row
) {
    if (num_k_heads < 1 || num_v_heads < 1 || (num_v_heads % num_k_heads) != 0) {
        return -1;
    }
    const int g = num_v_heads / num_k_heads;
    if ((g != 1 && g != 2) || num_slots < 1 || num_slots > MAX_T) {
        return -2;
    }
    const int use_pdl = (enable_pdl && pdl_enabled()) ? 1 : 0;
    cudaError_t err;
    if (g == 2) {
        err = evict_state
            ? launch_variant<2, true>(
                  stream, num_k_heads, num_v_heads, num_slots, gate_is_sigmoid,
                  dt_bias_is_fp32, norm_w_is_fp32, silu_conv, use_pdl, defer_last_store,
                  scale, norm_eps, mixed_qkv, conv_w, conv_bias, conv_state,
                  a_ptr, b_ptr, A_log, dt_bias, state_indices, cu_seqlens,
                  num_accepted_tokens, ssm_state, output_gate, norm_weight,
                  core_attn_out, stride_qkv_row, stride_conv_slot, stride_conv_dim,
                  stride_conv_tok, stride_a_row, stride_b_row, stride_state_slot,
                  stride_z_row, stride_out_row)
            : launch_variant<2, false>(
                  stream, num_k_heads, num_v_heads, num_slots, gate_is_sigmoid,
                  dt_bias_is_fp32, norm_w_is_fp32, silu_conv, use_pdl, defer_last_store,
                  scale, norm_eps, mixed_qkv, conv_w, conv_bias, conv_state,
                  a_ptr, b_ptr, A_log, dt_bias, state_indices, cu_seqlens,
                  num_accepted_tokens, ssm_state, output_gate, norm_weight,
                  core_attn_out, stride_qkv_row, stride_conv_slot, stride_conv_dim,
                  stride_conv_tok, stride_a_row, stride_b_row, stride_state_slot,
                  stride_z_row, stride_out_row);
    } else {
        err = evict_state
            ? launch_variant<1, true>(
                  stream, num_k_heads, num_v_heads, num_slots, gate_is_sigmoid,
                  dt_bias_is_fp32, norm_w_is_fp32, silu_conv, use_pdl, defer_last_store,
                  scale, norm_eps, mixed_qkv, conv_w, conv_bias, conv_state,
                  a_ptr, b_ptr, A_log, dt_bias, state_indices, cu_seqlens,
                  num_accepted_tokens, ssm_state, output_gate, norm_weight,
                  core_attn_out, stride_qkv_row, stride_conv_slot, stride_conv_dim,
                  stride_conv_tok, stride_a_row, stride_b_row, stride_state_slot,
                  stride_z_row, stride_out_row)
            : launch_variant<1, false>(
                  stream, num_k_heads, num_v_heads, num_slots, gate_is_sigmoid,
                  dt_bias_is_fp32, norm_w_is_fp32, silu_conv, use_pdl, defer_last_store,
                  scale, norm_eps, mixed_qkv, conv_w, conv_bias, conv_state,
                  a_ptr, b_ptr, A_log, dt_bias, state_indices, cu_seqlens,
                  num_accepted_tokens, ssm_state, output_gate, norm_weight,
                  core_attn_out, stride_qkv_row, stride_conv_slot, stride_conv_dim,
                  stride_conv_tok, stride_a_row, stride_b_row, stride_state_slot,
                  stride_z_row, stride_out_row);
    }
    return static_cast<int>(err);
}
