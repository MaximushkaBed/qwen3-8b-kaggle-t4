struct WarpIO {
  unsigned int addr[32], a[32][2], b[32];
  float shfl[32];
};
static WarpIO warpIO[8];
static uintptr_t smem_hi;
static unsigned smem_addr(const void *p) {
  const auto n = reinterpret_cast<uintptr_t>(p);
  smem_hi = n & ~uintptr_t(0xffffffffU);
  return uint32_t(n);
}
static uint16_t *smem(unsigned n) {
  return reinterpret_cast<uint16_t *>(smem_hi | n);
}
static unsigned halves(uint16_t lo, uint16_t hi) {
  return uint32_t(hi) << 16 | lo;
}
static float half(unsigned bits, int part) {
  const uint16_t h = bits >> (part * 16);
  return static_cast<float>(std::bit_cast<_Float16>(h));
}
static unsigned pack_half2(float a, float b) {
  return halves(std::bit_cast<uint16_t>(_Float16(a)),
                std::bit_cast<uint16_t>(_Float16(b)));
}
static void ldsm(unsigned addr, bool trans, unsigned &a, unsigned &b,
                 unsigned &c, unsigned &d) {
  const int lane = threadIdx.x % 32;
  auto &w = warpIO[threadIdx.x / 32];
  w.addr[lane] = addr;
  rendezvous();
  unsigned *rs[] = {&a, &b, &c, &d};
  for (int m = 0; m < 4; ++m) {
    uint16_t h[2];
    for (int e = 0; e < 2; ++e) {
      const int r = trans ? 2 * (lane % 4) + e : lane / 4;
      const int k = trans ? lane / 4 : 2 * (lane % 4) + e;
      h[e] = smem(w.addr[m * 8 + r])[k];
    }
    *rs[m] = halves(h[0], h[1]);
  }
  rendezvous();
}
static void ldsm_x4(unsigned x, unsigned &a, unsigned &b, unsigned &c,
                    unsigned &d) {
  ldsm(x, false, a, b, c, d);
}
static void ldsm_x4_t(unsigned x, unsigned &a, unsigned &b, unsigned &c,
                      unsigned &d) {
  ldsm(x, true, a, b, c, d);
}
static void mma1688(float *acc, unsigned a0, unsigned a1, unsigned b) {
  const int lane = threadIdx.x % 32;
  auto &w = warpIO[threadIdx.x / 32];
  w.a[lane][0] = a0;
  w.a[lane][1] = a1;
  w.b[lane] = b;
  rendezvous();
  for (int i = 0; i < 4; ++i) {
    const int row = lane / 4 + (i / 2) * 8, col = (lane % 4) * 2 + i % 2;
    float dot = 0;
    for (int k = 0; k < 8; ++k)
      dot += half(w.a[4 * (row % 8) + k / 2][row / 8], k % 2) *
             half(w.b[4 * col + k / 2], k % 2);
    acc[i] += dot;
  }
  rendezvous();
}
static float fast_exp2(float x) { return std::exp2(x); }
static float __shfl_xor_sync(unsigned, float x, int off) {
  const int lane = threadIdx.x % 32;
  auto &w = warpIO[threadIdx.x / 32];
  w.shfl[lane] = x;
  rendezvous();
  float result = w.shfl[lane ^ off];
  rendezvous();
  return result;
}
static U4 ldg16(const u16 *p) {
  U4 z;
  std::memcpy(&z, p, 16);
  return z;
}
static void sts16(unsigned addr, const U4 &z) {
  std::memcpy(smem(addr), &z, 16);
}
