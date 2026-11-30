#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ucontext.h>
#include <vector>
#define __device__
#define __forceinline__ inline
#define __global__
#define __launch_bounds__(a, b)
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
struct Id {
  int x, y;
};
static Id threadIdx, blockIdx;
static ucontext_t mainctx, fibers[256];
static char stacks[256][32768];
static bool done[256];
static int current;
static void rendezvous() { swapcontext(&fibers[current], &mainctx); }
#define __syncthreads() rendezvous()
static float __int_as_float(unsigned int v) { return std::bit_cast<float>(v); }
