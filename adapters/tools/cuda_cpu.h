// cuda_cpu.h -- run the upstream CUDA-runtime programs on the CPU, for the frozen reference.
//
// The reference path of this project (notes/decisions.md, D06): the PINNED UPSTREAM .cu source,
// unmodified except for the launch syntax (rewritten by adapters/tools/cu2cpu.py) and the
// shot-count override (D07), compiled by g++ and executed on the CPU. It never touches a GPU.
//
// Exactness argument: no kernel of the upstream sources uses __shared__, __syncthreads or an
// atomic (checked by cu2cpu.py, which refuses a source that does), so every thread of a launch is
// independent and running them one after another gives the result the CUDA semantics define.
// Blocks of one launch are spread over OpenMP threads; threads of a block run in order.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <time.h>
#include <unistd.h>
#include <math.h>
#include <mutex>
#include <unordered_set>

#define __global__
#define __device__
#define __host__
#define __constant__
#define __forceinline__ inline

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

static thread_local dim3 threadIdx(0, 0, 0), blockIdx(0, 0, 0), blockDim(1, 1, 1), gridDim(1, 1, 1);

typedef int cudaError_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1,
                      cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3, cudaMemcpyDefault = 4 };

// Device allocations are tracked so that cudaFree behaves as CUDA's does: freeing a pointer that
// is not a live allocation (upstream frees rotated pointers twice) returns an error, never crashes.
static std::mutex cpu_alloc_mu;
static std::unordered_set<void *> cpu_allocs;
enum { cudaErrorInvalidValue = 1 };
// Every device allocation carries CPU_SLACK zeroed bytes past its end. Some upstream kernels
// guard with the padded grid size instead of the buffer size (cal_illumination in the 2D TTI RTM:
// `id < nnx*nnz` on an nx*nz buffer) and so touch up to one block past the end. On a GPU that
// undefined access lands in allocation padding; here the slack plays that part, so it can never
// corrupt another array or the heap. Values inside the buffer are unaffected.
#ifndef CPU_SLACK_BYTES
#define CPU_SLACK_BYTES (1 << 20)   // -DCPU_SLACK_BYTES=0 for the AddressSanitizer check
#endif
static const size_t CPU_SLACK = CPU_SLACK_BYTES;
template <class T> static inline cudaError_t cudaMalloc(T **p, size_t n) {
    *p = (T *)std::calloc(n + CPU_SLACK, 1);
    if (!*p) { std::fprintf(stderr, "cuda_cpu: out of memory (%zu bytes)\n", n); std::exit(3); }
    std::lock_guard<std::mutex> g(cpu_alloc_mu);
    cpu_allocs.insert((void *)*p);
    return cudaSuccess;
}
// Host allocations get the same slack. adcigs_smiled (vti2d_FD_RTM) writes one block past its
// malloc'd scratch buffer; the values it outputs never depend on that tail, but the write would
// corrupt the heap. Defined after the system headers, so it only renames calls in upstream code.
static inline void *cpu_host_malloc(size_t n) { return std::calloc(n + CPU_SLACK, 1); }
#define malloc(n) cpu_host_malloc(n)
static inline cudaError_t cudaFree(void *p) {
    std::lock_guard<std::mutex> g(cpu_alloc_mu);
    if (p == nullptr) return cudaSuccess;
    if (!cpu_allocs.erase(p)) return cudaErrorInvalidValue;
    std::free(p);
    return cudaSuccess;
}
static inline cudaError_t cudaMemset(void *p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
static inline cudaError_t cudaMemcpy(void *d, const void *s, size_t n, cudaMemcpyKind) {
    std::memmove(d, s, n); return cudaSuccess;
}
static inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
static inline cudaError_t cudaDeviceReset() { return cudaSuccess; }
static inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
static inline cudaError_t cudaThreadSynchronize() { return cudaSuccess; }
static inline cudaError_t cudaGetLastError() { return cudaSuccess; }
static inline const char *cudaGetErrorString(cudaError_t) { return "no error"; }

// CUDA's device min/max for mixed int/float arguments.
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }
static inline float min(float a, float b) { return a < b ? a : b; }
static inline float max(float a, float b) { return a > b ? a : b; }
static inline double min(double a, double b) { return a < b ? a : b; }
static inline double max(double a, double b) { return a > b ? a : b; }

// kernel<<<g, b>>>(args...)  is rewritten to  cpu_launch<kernel>(dim3(g), dim3(b), args...)
template <auto K, class... A> static void cpu_launch(dim3 g, dim3 b, A... a) {
    const long nb = (long)g.x * g.y * g.z;
#pragma omp parallel for schedule(dynamic, 16) if (nb > 1)
    for (long bi = 0; bi < nb; ++bi) {
        gridDim = g;
        blockDim = b;
        blockIdx = dim3((unsigned)(bi % g.x), (unsigned)((bi / g.x) % g.y), (unsigned)(bi / ((long)g.x * g.y)));
        for (unsigned tz = 0; tz < b.z; ++tz)
            for (unsigned ty = 0; ty < b.y; ++ty)
                for (unsigned tx = 0; tx < b.x; ++tx) {
                    threadIdx = dim3(tx, ty, tz);
                    K(a...);
                }
    }
}
