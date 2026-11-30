// A warp computes 16 output rows by 8 columns, using two m16n8k8 operations
// per packed 8x16 weight tile. The four consecutive words owned by one lane
// are prearranged as two half2 fragments. K partitions reduce in FP32.
using u16 = unsigned short;
using u32 = unsigned int;

__device__ __forceinline__ u16 to_half(float x) {
    u16 bits;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(bits) : "f"(x));
    return bits;
}

__device__ __forceinline__ u16 unpack_word(u32 sm, u32 code, u32 upper, u32 desc) {
    u32 exponent = desc >> 31 ? (upper << 4) | code : (code == 15 ? 0 : (desc & 255) + code);
    u32 bf = ((sm & 128) << 8) | (exponent << 7) | (sm & 127);
    return to_half(__uint_as_float(bf << 16));
}

__device__ __forceinline__ void mma(float (&d)[4], u32 a0, u32 a1, u32 b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b));
}

template<bool Packed, int Split>
__device__ void project(const u32* x, const u32* dense, const u32* descriptors,
                        const u32* sign_mant, const u16* exponents, const u16* high,
                        u32* output, int m, int n, int k) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int group = lane >> 2, pair = lane & 3;
    int row = 16 * blockIdx.y + group;
    int n_tile = blockIdx.x, tiles_k = k / 16;
    float sums[4] = {};
    for (int tile_k = warp; tile_k < tiles_k; tile_k += Split) {
        int tile = n_tile * tiles_k + tile_k;
        u32 b[2];
        if (Packed) {
            u32 desc = descriptors[tile];
            u32 sm = sign_mant[tile * 32 + lane];
            u32 nib = exponents[tile * 32 + lane];
            u32 upper = (desc >> 31) ? high[(desc & 0x7fffffff) * 32 + lane] : 0;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int s = 2 * j;
                u32 lo = unpack_word((sm >> (8*s)) & 255, (nib >> (4*s)) & 15, (upper >> (4*s)) & 15, desc);
                u32 hi = unpack_word((sm >> (8*s+8)) & 255, (nib >> (4*s+4)) & 15, (upper >> (4*s+4)) & 15, desc);
                b[j] = lo | (hi << 16);
            }
        } else {
            b[0] = dense[(tile * 32 + lane) * 2];
            b[1] = dense[(tile * 32 + lane) * 2 + 1];
        }
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            int col_pair = tile_k * 8 + part * 4 + pair;
            u32 a0 = row < m ? x[row * (k/2) + col_pair] : 0;
            u32 a1 = row + 8 < m ? x[(row+8) * (k/2) + col_pair] : 0;
            mma(sums, a0, a1, b[part]);
        }
    }
    if (Split > 1) {
        __shared__ float partial[Split][32][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) partial[warp][lane][j] = sums[j];
        __syncthreads();
        if (warp != 0) return;
        #pragma unroll
        for (int w = 1; w < Split; ++w)
            #pragma unroll
            for (int j = 0; j < 4; ++j) sums[j] += partial[w][lane][j];
    }
    int col_pair = n_tile * 4 + pair;
    if (row < m) output[row * (n/2) + col_pair] = u32(to_half(sums[0])) | (u32(to_half(sums[1])) << 16);
    if (row + 8 < m) output[(row+8) * (n/2) + col_pair] = u32(to_half(sums[2])) | (u32(to_half(sums[3])) << 16);
}

#define ENTRY(name, packed, split) \
extern "C" __global__ void name(const u32* x, const u32* dense, const u32* descriptors, \
    const u32* sign_mant, const u16* exponents, const u16* high, u32* y, int m, int n, int k) { \
    project<packed, split>(x, dense, descriptors, sign_mant, exponents, high, y, m, n, k); \
}
ENTRY(packed1, true, 1)
ENTRY(packed4, true, 4)
ENTRY(dense1, false, 1)
ENTRY(dense4, false, 4)
