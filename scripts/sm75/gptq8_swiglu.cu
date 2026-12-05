// Input rows are verification tokens (1..8). Each CTA owns 16 intermediate
// channels and computes both their gate and up projections. Each thread loads
// 16 original GPTQ bytes per 32 input channels in SM75 MMA fragment order.
using u16 = unsigned short;
using u32 = unsigned int;

__device__ __forceinline__ u16 as_half(float x) {
    u16 out;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float as_float(u16 x) {
    float out;
    asm("cvt.f32.f16 %0,%1;" : "=f"(out) : "h"(x));
    return out;
}

template<int Selector>
__device__ __forceinline__ u32 dequant_pair(u32 bytes, u32 scale) {
    // With exponent 0x6400, each low byte adds an integer to 1024.
    // Subtract 1152 to recover the checkpoint's zero point of 128.
    u32 out = __byte_perm(bytes, 0x64646464u, Selector);
    asm("sub.rn.f16x2 %0,%0,%1;" : "+r"(out) : "r"(0x64806480u));
    asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(out) : "r"(scale));
    return out;
}

template<int Split, bool Marlin>
__device__ void gate_up(const u32* x, const uint4* weights, const u16* scales,
                        u16* y, int m, int width, int k) {
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int side = warp / Split;
    int partition = warp % Split;
    int tile = blockIdx.x + side * (width / 16);
    int group = lane / 4, pair = lane % 4;
    int channel = tile * 16 + group;
    float acc[4] = {};
    for (int g = partition; g < k / 128; g += Split) {
        int scale_offset = Marlin ? (channel / 64) * 64 + group * 8 + (channel % 64) / 8 : channel;
        const u16* sc = scales + g * (2 * width) + scale_offset;
        u32 s0 = u32(sc[0]) * 0x10001u;
        u32 s1 = u32(sc[Marlin ? 1 : 8]) * 0x10001u;
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            int k32 = g * 4 + chunk;
            uint4 packed;
            if constexpr (Marlin) {
                // A Marlin 16x64 tile gives each lane two words for each 16 outputs.
                // Each word stores bytes from the two K=8 steps interleaved 0,2,1,3.
                const uint2* source = reinterpret_cast<const uint2*>(weights);
                int tile_stride = (2 * width / 64) * 32 * 4;
                int idx = (k32 * 2 * tile_stride) + ((tile / 4) * 32 + lane) * 4 + tile % 4;
                uint2 first = source[idx], second = source[idx + tile_stride];
                packed.x = __byte_perm(first.x, first.y, 0x6420);
                packed.y = __byte_perm(first.x, first.y, 0x7531);
                packed.z = __byte_perm(second.x, second.y, 0x6420);
                packed.w = __byte_perm(second.x, second.y, 0x7531);
            } else {
                packed = weights[(tile * (k / 32) + k32) * 32 + lane];
            }
            const u32 parts[4] = {packed.x, packed.y, packed.z, packed.w};
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                u32 a0 = dequant_pair<0x4140>(parts[step], s0);
                u32 a1 = dequant_pair<0x4342>(parts[step], s1);
                u32 b = group < m ? x[group * (k / 2) + k32 * 16 + step * 4 + pair] : 0;
                asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                    : "r"(a0), "r"(a1), "r"(b));
            }
        }
    }
    __shared__ float partial[2][Split][4][32];
    #pragma unroll
    for (int j = 0; j < 4; ++j) partial[side][partition][j][lane] = acc[j];
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int token = 2 * pair + j % 2;
        if (token >= m) continue;
        float gate = acc[j], up = partial[1][0][j][lane];
        #pragma unroll
        for (int part = 1; part < Split; ++part) {
            gate += partial[0][part][j][lane];
            up += partial[1][part][j][lane];
        }
        gate = as_float(as_half(gate));
        up = as_float(as_half(up));
        float activation = as_float(as_half(gate / (1.0f + expf(-gate))));
        y[token * width + channel + 8 * (j / 2)] = as_half(activation * up);
    }
}
#define ENTRY(name, split, marlin) \
extern "C" __global__ void name(const u32* x, const uint4* w, \
    const u16* scales, u16* y, int m, int width, int k) { \
    gate_up<split, marlin>(x, w, scales, y, m, width, k); \
}
ENTRY(swiglu_s1, 1, false)
ENTRY(swiglu_s2, 2, false)
ENTRY(swiglu_s4, 4, false)
ENTRY(swiglu_s8, 8, false)
ENTRY(marlin_s1, 1, true)
ENTRY(marlin_s2, 2, true)
ENTRY(marlin_s4, 4, true)
ENTRY(marlin_s8, 8, true)

// Each lane consumes all 32 bytes from its Marlin 16x64 tile. Four output
// fragments reuse the same activation fragment and cover adjacent channels.
template<int Split>
__device__ void marlin_wide(const u32* x, const uint4* weights, const u16* scales,
                            u16* y, int m, int width, int k) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int side = warp / Split, partition = warp % Split;
    int group = lane / 4, pair = lane % 4;
    int nt = blockIdx.x + side * (width / 64);
    float d[4][4] = {};
    for (int g = partition; g < k / 128; g += Split) {
        const uint2* sc = reinterpret_cast<const uint2*>(scales + 2 * width * g + nt * 64 + group * 8);
        uint2 lo = sc[0], hi = sc[1];
        u32 scale[4] = {lo.x,lo.y,hi.x,hi.y};
        #pragma unroll
        for (int inner = 0; inner < 8; ++inner) {
            int kt = g * 8 + inner;
            int address = ((kt * (2 * width / 64) + nt) * 32 + lane) * 2;
            uint4 low = weights[address], high = weights[address+1];
            u32 words[8] = {low.x,low.y,low.z,low.w,high.x,high.y,high.z,high.w};
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                u32 b = group < m ? x[group * (k/2) + kt*8 + step*4 + pair] : 0;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    u32 s0 = (scale[t] & 65535) * 0x10001u;
                    u32 s1 = (scale[t] >> 16) * 0x10001u;
                    u32 a0 = step ? dequant_pair<0x4341>(words[2*t],s0) : dequant_pair<0x4240>(words[2*t],s0);
                    u32 a1 = step ? dequant_pair<0x4341>(words[2*t+1],s1) : dequant_pair<0x4240>(words[2*t+1],s1);
                    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                        : "+f"(d[t][0]), "+f"(d[t][1]), "+f"(d[t][2]), "+f"(d[t][3])
                        : "r"(a0), "r"(a1), "r"(b));
                }
            }
        }
    }
    __shared__ float partial[2][Split][4][4][32];
    #pragma unroll
    for (int t = 0; t < 4; ++t)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            partial[side][partition][t][j][lane] = d[t][j];
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int token = 2*pair + j%2;
            if (token >= m) continue;
            float gate = d[t][j], up = partial[1][0][t][j][lane];
            #pragma unroll
            for (int p = 1; p < Split; ++p) {
                gate += partial[0][p][t][j][lane];
                up += partial[1][p][t][j][lane];
            }
            gate = as_float(as_half(gate));
            up = as_float(as_half(up));
            float activation = as_float(as_half(gate / (1.0f + expf(-gate))));
            y[token * width + nt*64 + 16*t + group + 8*(j/2)] = as_half(activation * up);
        }
    }
}
#define WIDE(split) \
extern "C" __global__ void wide_s##split(const u32* x, const uint4* w, \
    const u16* scales, u16* y, int m, int width, int k) { \
    marlin_wide<split>(x, w, scales, y, m, width, k); \
}
WIDE(1)
WIDE(2)
WIDE(4)
WIDE(8)
