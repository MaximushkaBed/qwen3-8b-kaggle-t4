// Paged FP16 causal prefill attention for SM75 (Turing / T4), written from
// scratch for this repository. Header-free: tensor-core math is explicit inline
// PTX `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (FP16 in, FP32
// accumulate) for BOTH S = Q K^T and O += P V; operands come from `ldmatrix`
// (`.trans` for V). Fragment layouts follow the PTX ISA, section "Matrix
// Fragments for mma.m16n8k8" (NVIDIA, PTX ISA 8.x). Online softmax follows
// FlashAttention-2 (Dao, arXiv:2307.08691); no code is copied from it.
//
// Scope (everything else must be rejected by the host-side guards):
//   * dense causal attention, q position offset = seqused_k[s] - q_len[s]
//   * FP16 Q/K/V/out, head_dim 128, exactly 4 query heads per KV head
//   * q/out: [tokens, heads, 128], arbitrary token/head strides, dim stride 1
//   * K/V cache: [num_blocks, block_size, kv_heads, 128], arbitrary strides
//     with dim stride 1 (stock vLLM views from kv_cache.unbind(1))
//   * int32 cu_seqlens_q [num_seqs+1], seqused_k [num_seqs],
//     block_table [num_seqs, max_blocks] (row stride arbitrary)
//   * no sliding window, softcap, ALiBi, sinks, qq-bias or FP8 scales
//
// Work decomposition: grid = (sum_s floor-trick q-blocks, num_kv_heads).
// A CTA owns BLOCK_Q tokens of one sequence and the 4 query heads of one KV
// head; warp w handles head (w % 4) and token group (w / 4) -> a 16-row MMA
// tile. Every warp of the CTA consumes the same K/V tile from shared memory,
// so each paged K/V row is read once per CTA for 4 heads (GQA reuse).
// No global buffers besides inputs/outputs; S/P live only in registers.

#ifndef TOKEN_GROUPS
#define TOKEN_GROUPS 2
#endif
#ifndef BLOCK_N
#define BLOCK_N 32
#endif

#define HEAD_DIM 128
#define QPK 4
#define BLOCK_Q (16 * TOKEN_GROUPS)
#define NUM_WARPS (QPK * TOKEN_GROUPS)
#define NUM_THREADS (32 * NUM_WARPS)
#define CHUNKS (HEAD_DIM / 8)          // 16-byte chunks per K/V row
#define KSTEPS (HEAD_DIM / 8)          // k=8 steps for QK^T
#define NTILES (BLOCK_N / 8)           // n=8 key tiles per KV tile
#define DTILES (HEAD_DIM / 8)          // n=8 dim tiles for PV
#define LOADS ((BLOCK_N * CHUNKS) / NUM_THREADS)

#if (BLOCK_N * CHUNKS) % NUM_THREADS != 0
#error "BLOCK_N * 16 must be a multiple of the thread count"
#endif
#if BLOCK_N % 8 != 0
#error "BLOCK_N must be a multiple of 8"
#endif

typedef unsigned short u16;
typedef unsigned int u32;
typedef long long i64;

struct Params {
    const u16* q;
    const u16* k;
    const u16* v;
    u16* out;
    const int* cu_seqlens_q;
    const int* seqused_k;
    const int* block_table;
    i64 q_stride_t, q_stride_h;
    i64 o_stride_t, o_stride_h;
    i64 k_stride_b, k_stride_t, k_stride_h;
    i64 v_stride_b, v_stride_t, v_stride_h;
    i64 bt_stride;
    int num_seqs;
    int block_size;
    int num_q_heads;
    int num_kv_heads;
    float scale_log2;  // softmax_scale * log2(e)
    int pad0;
};

struct U4 { u32 x, y, z, w; };

static __device__ __forceinline__ u32 smem_addr(const void* p) {
    u32 r;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
                 : "=r"(r) : "l"(p));
    return r;
}

// Shared-memory asm is volatile + "memory": the ldmatrix addresses are
// loop-invariant, so without this the compiler could hoist the loads out of
// the KV loop / across bar.sync.
static __device__ __forceinline__ void ldsm_x4(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

static __device__ __forceinline__ void ldsm_x4_t(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

// D = A(16x8, row) * B(8x8, col) + D, FP16 inputs, FP32 accumulators.
// Pure register op: not volatile, so the scheduler may interleave it.
static __device__ __forceinline__ void mma1688(float* d, u32 a0, u32 a1, u32 b0) {
    asm(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

static __device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

static __device__ __forceinline__ u32 pack_half2(float lo, float hi) {
    u16 a, b;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(a) : "f"(lo));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(b) : "f"(hi));
    return (u32)a | ((u32)b << 16);
}

static __device__ __forceinline__ U4 ldg16(const u16* p) {
    U4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

static __device__ __forceinline__ void sts16(u32 addr, const U4& v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// XOR swizzle of 16-byte chunks: the 8 rows read by one ldmatrix 8x8 matrix
// land in 8 distinct bank groups (row pitch is 256 B, which would otherwise
// put all 8 rows in the same banks).
static __device__ __forceinline__ int swz(int row, int chunk) {
    return (row * CHUNKS + (chunk ^ (row & 7))) * 8;
}

// Largest s in [0, num_seqs) with cu[s] / BLOCK_Q + s <= block_idx (the
// left-hand side is strictly increasing in s).
static __device__ __forceinline__ int find_seq(const int* cu, int num_seqs, int block_idx) {
    int lo = 0, hi = num_seqs;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (cu[mid] / BLOCK_Q + mid <= block_idx) lo = mid; else hi = mid;
    }
    return lo;
}

static __device__ __forceinline__ void load_kv_tile(
    const Params& p, int seq, int kvh, int kv0, int ctx, U4* kr, U4* vr) {
#pragma unroll
    for (int i = 0; i < LOADS; ++i) {
        const int id = threadIdx.x + i * NUM_THREADS;
        const int row = id / CHUNKS;
        const int chunk = id % CHUNKS;
        const int key = kv0 + row;
        if (key < ctx) {
            const int blk = p.block_table[(i64)seq * p.bt_stride + key / p.block_size];
            const int off = key % p.block_size;
            kr[i] = ldg16(p.k + (i64)blk * p.k_stride_b + (i64)off * p.k_stride_t +
                          (i64)kvh * p.k_stride_h + chunk * 8);
            vr[i] = ldg16(p.v + (i64)blk * p.v_stride_b + (i64)off * p.v_stride_t +
                          (i64)kvh * p.v_stride_h + chunk * 8);
        } else {
            // Zero-fill: masked P is exactly 0, and 0 * garbage could be NaN.
            kr[i] = U4{0u, 0u, 0u, 0u};
            vr[i] = U4{0u, 0u, 0u, 0u};
        }
    }
}

static __device__ __forceinline__ void store_kv_tile(u32 sk, u32 sv, const U4* kr, const U4* vr) {
#pragma unroll
    for (int i = 0; i < LOADS; ++i) {
        const int id = threadIdx.x + i * NUM_THREADS;
        const int o = swz(id / CHUNKS, id % CHUNKS) * 2;  // bytes
        sts16(sk + o, kr[i]);
        sts16(sv + o, vr[i]);
    }
}

extern "C" __global__ void __launch_bounds__(NUM_THREADS, 1)
t4_paged_prefill_fwd(const Params p) {
    __shared__ __align__(128) u16 sK[BLOCK_N * HEAD_DIM];
    __shared__ __align__(128) u16 sV[BLOCK_N * HEAD_DIM];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;   // MMA "groupID"
    const int tig = lane & 3;    // MMA "threadID_in_group"
    const int kvh = blockIdx.y;

    const int seq = find_seq(p.cu_seqlens_q, p.num_seqs, blockIdx.x);
    const int q_start = p.cu_seqlens_q[seq];
    const int q_len = p.cu_seqlens_q[seq + 1] - q_start;
    const int t0 = (blockIdx.x - (q_start / BLOCK_Q + seq)) * BLOCK_Q;
    if (t0 >= q_len) return;  // CTA-uniform
    const int ctx = p.seqused_k[seq];
    const int prefix = ctx - q_len;  // absolute position of local token 0

    const int head = kvh * QPK + (warp % QPK);
    const int tok0 = t0 + (warp / QPK) * 16 + gid;  // rows gid and gid+8
    const int tok1 = tok0 + 8;
    const bool v0 = tok0 < q_len;
    const bool v1 = tok1 < q_len;
    const int pos0 = prefix + tok0;
    const int pos1 = prefix + tok1;

    // Q A-fragments, resident for the whole KV loop (32 regs).
    u32 qa[KSTEPS][2];
    {
        const u16* q0 = p.q + (i64)(q_start + tok0) * p.q_stride_t + (i64)head * p.q_stride_h + tig * 2;
        const u16* q1 = q0 + 8 * p.q_stride_t;
#pragma unroll
        for (int k = 0; k < KSTEPS; ++k) {
            qa[k][0] = v0 ? *(const u32*)(q0 + k * 8) : 0u;
            qa[k][1] = v1 ? *(const u32*)(q1 + k * 8) : 0u;
        }
    }

    float o[DTILES][4];
#pragma unroll
    for (int d = 0; d < DTILES; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    float m0 = -__int_as_float(0x7f800000), m1 = m0;  // -inf
    float l0 = 0.f, l1 = 0.f;                         // per-thread partial sums

    // Keys needed by this CTA: [0, prefix + min(t0 + BLOCK_Q, q_len)).
    const int last_tok = (t0 + BLOCK_Q < q_len ? t0 + BLOCK_Q : q_len);
    const int kv_end = prefix + last_tok;
    // Tiles fully at or below this key need no mask for any row of this warp.
    const int warp_min_pos = prefix + t0 + (warp / QPK) * 16;

    const u32 sk = smem_addr(sK);
    const u32 sv = smem_addr(sV);

    U4 kr[LOADS], vr[LOADS];
    load_kv_tile(p, seq, kvh, 0, ctx, kr, vr);
    store_kv_tile(sk, sv, kr, vr);
    __syncthreads();

    for (int kv0 = 0; kv0 < kv_end; kv0 += BLOCK_N) {
        const bool has_next = kv0 + BLOCK_N < kv_end;
        if (has_next) load_kv_tile(p, seq, kvh, kv0 + BLOCK_N, ctx, kr, vr);

        // ---- S = Q K^T (16 x BLOCK_N per warp) ----
        float s[NTILES][4];
#pragma unroll
        for (int n = 0; n < NTILES; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < KSTEPS; kk += 4) {
#pragma unroll
            for (int n = 0; n < NTILES; ++n) {
                u32 b0, b1, b2, b3;
                // matrix (lane>>3): keys n*8..n*8+7, dim chunk kk + (lane>>3)
                ldsm_x4(sk + swz(n * 8 + (lane & 7), kk + (lane >> 3)) * 2, b0, b1, b2, b3);
                mma1688(s[n], qa[kk + 0][0], qa[kk + 0][1], b0);
                mma1688(s[n], qa[kk + 1][0], qa[kk + 1][1], b1);
                mma1688(s[n], qa[kk + 2][0], qa[kk + 2][1], b2);
                mma1688(s[n], qa[kk + 3][0], qa[kk + 3][1], b3);
            }
        }

        // ---- scale, causal mask, online softmax ----
        const bool need_mask = (kv0 + BLOCK_N - 1 > warp_min_pos) || (kv0 + BLOCK_N > ctx);
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int n = 0; n < NTILES; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float a = s[n][e] * p.scale_log2;
                float b = s[n][2 + e] * p.scale_log2;
                if (need_mask) {
                    const int key = kv0 + n * 8 + tig * 2 + e;
                    if (key > pos0 || key >= ctx) a = -__int_as_float(0x7f800000);
                    if (key > pos1 || key >= ctx) b = -__int_as_float(0x7f800000);
                }
                s[n][e] = a;
                s[n][2 + e] = b;
                mx0 = fmaxf(mx0, a);
                mx1 = fmaxf(mx1, b);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        // Key 0 is visible to every row and lies in the first tile, so mx is
        // finite from the first iteration on; exp2(-inf - finite) == 0.
        const float al0 = fast_exp2(m0 - mx0);
        const float al1 = fast_exp2(m1 - mx1);
        m0 = mx0;
        m1 = mx1;
        l0 *= al0;
        l1 *= al1;
#pragma unroll
        for (int d = 0; d < DTILES; ++d) {
            o[d][0] *= al0; o[d][1] *= al0;
            o[d][2] *= al1; o[d][3] *= al1;
        }
        // P as FP16 A-fragments: the m16n8 accumulator layout of key tile n is
        // exactly the m16n8k8 A layout for k-step n.
        u32 pa[NTILES][2];
#pragma unroll
        for (int n = 0; n < NTILES; ++n) {
            const float p00 = fast_exp2(s[n][0] - m0), p01 = fast_exp2(s[n][1] - m0);
            const float p10 = fast_exp2(s[n][2] - m1), p11 = fast_exp2(s[n][3] - m1);
            l0 += p00 + p01;
            l1 += p10 + p11;
            pa[n][0] = pack_half2(p00, p01);
            pa[n][1] = pack_half2(p10, p11);
        }

        // ---- O += P V ----
#pragma unroll
        for (int n = 0; n < NTILES; ++n) {
#pragma unroll
            for (int dc = 0; dc < DTILES; dc += 4) {
                u32 b0, b1, b2, b3;
                // matrix (lane>>3): keys n*8..n*8+7 (rows), dim chunk dc + (lane>>3)
                ldsm_x4_t(sv + swz(n * 8 + (lane & 7), dc + (lane >> 3)) * 2, b0, b1, b2, b3);
                mma1688(o[dc + 0], pa[n][0], pa[n][1], b0);
                mma1688(o[dc + 1], pa[n][0], pa[n][1], b1);
                mma1688(o[dc + 2], pa[n][0], pa[n][1], b2);
                mma1688(o[dc + 3], pa[n][0], pa[n][1], b3);
            }
        }

        if (has_next) {
            __syncthreads();  // everyone is done reading this tile
            store_kv_tile(sk, sv, kr, vr);
            __syncthreads();
        }
    }

    // ---- normalize and store ----
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = 1.f / l0;
    const float inv1 = 1.f / l1;
    u16* o0 = p.out + (i64)(q_start + tok0) * p.o_stride_t + (i64)head * p.o_stride_h + tig * 2;
    u16* o1 = o0 + 8 * p.o_stride_t;
#pragma unroll
    for (int d = 0; d < DTILES; ++d) {
        if (v0) *(u32*)(o0 + d * 8) = pack_half2(o[d][0] * inv0, o[d][1] * inv0);
        if (v1) *(u32*)(o1 + d * 8) = pack_half2(o[d][2] * inv1, o[d][3] * inv1);
    }
}
