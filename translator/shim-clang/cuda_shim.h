// Minimal CUDA shim so `clang -x cuda -nocudainc` can parse kernels without a CUDA
// install. clang bundles __clang_cuda_builtin_vars.h (threadIdx/blockIdx/...) in its
// resource dir but -nocudainc suppresses the runtime wrapper that defines the
// execution-space qualifiers, so we supply those ourselves.
#ifndef CUDA_SHIM_H
#define CUDA_SHIM_H

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__   __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __launch_bounds__(...)
#define __forceinline__ inline

#include <__clang_cuda_builtin_vars.h>

// CUDA vector types (clang's are in cuda's vector_types.h, which we don't have)
struct float2 { float x, y; };
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };
struct int2 { int x, y; };
struct int4 { int x, y, z, w; };
typedef struct float2 float2; typedef struct float3 float3;
typedef struct float4 float4; typedef struct int2 int2; typedef struct int4 int4;

// device math / intrinsics used by generated kernels, declared not defined
extern "C" {
__device__ float fabsf(float);
__device__ float fmaxf(float, float);
__device__ float fminf(float, float);
// fused multiply-add: SINGLE rounding, so it is NOT mul-then-add over Float32.
// Declared so clang resolves the call (undeclared -> RecoveryExpr, which
// refused 15 conv kernels); translated as an OPAQUE pure symbol (PURE_MATH),
// never as a*b+c -- misrepresenting the rounding would be an unfaithful mirror.
__device__ float fmaf(float, float, float);
__device__ float expf(float);
__device__ float logf(float);
__device__ float sqrtf(float);
__device__ float rsqrtf(float);
__device__ float tanhf(float);
__device__ float erff(float);   // missing -> clang RecoveryExpr, rejected 26_GELU_
__device__ float powf(float, float);
// MUST be declared even though uninterpreted: an UNDECLARED callee gets silently
// TYPO-CORRECTED by clang's error recovery (log1pf -> logf, __expf -> expf), which
// mistranslated 25_Swish and 29_Softplus at 4.24. The translator now also
// cross-checks every callee against the source text and rejects corrections.
__device__ float log1pf(float);
__device__ float expm1f(float);
__device__ float __expf(float);   // fast-math intrinsic: NOT expf
__device__ float __logf(float);   // fast-math intrinsic: NOT logf
__device__ void  __syncthreads(void);
__device__ float __shfl_down_sync(unsigned, float, unsigned, int = 32);
__device__ float __shfl_xor_sync(unsigned, float, int, int = 32);
__device__ float atomicAdd(float*, float);
__device__ int   atomicAdd(int*, int);
__device__ float atomicMax(float*, float);
}
template <typename T> __device__ T __ldg(const T* p) { return *p; }

// minimal ATen device-side surface used by generated reduction kernels
namespace at {
template <class T> struct numeric_limits {
  static __device__ T upper_bound();
  static __device__ T lower_bound();
  static __device__ T max();
  static __device__ T lowest();
  static __device__ T infinity();
};
template <class T> __device__ bool _isnan(T);
}
namespace std {
template <class T> struct numeric_limits {
  static __device__ T max();
  static __device__ T lowest();
  static __device__ T infinity();
};
}
#endif

/* ---- vericodegen L2-probe additions (parse-only surface) ---- */
#ifndef VCG_SHIM_EXTRAS
#define VCG_SHIM_EXTRAS
#define __align__(x) __attribute__((aligned(x)))
typedef __SIZE_TYPE__ size_t;
typedef int cudaError_t;
enum { cudaSuccess = 0 };
typedef struct CUstream_st* cudaStream_t;
typedef struct cudaEvent_st* cudaEvent_t;
extern "C" {
  cudaError_t cudaMalloc(void**, size_t);
  cudaError_t cudaFree(void*);
  cudaError_t cudaMemcpy(void*, const void*, size_t, int);
  cudaError_t cudaMemset(void*, int, size_t);
  cudaError_t cudaDeviceSynchronize(void);
  cudaError_t cudaGetLastError(void);
  const char* cudaGetErrorString(cudaError_t);
  int printf(const char*, ...);
}
enum { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2,
       cudaMemcpyDeviceToDevice = 3 };
__device__ unsigned int atomicAdd(unsigned int*, unsigned int);
__device__ unsigned long long atomicAdd(unsigned long long*, unsigned long long);
__device__ double atomicAdd(double*, double);
__device__ float atomicMax(float*, float);
__device__ float atomicMin(float*, float);
#endif
#ifndef VCG_SHIM_EXTRAS2
#define VCG_SHIM_EXTRAS2
__device__ inline float4 make_float4(float x, float y, float z, float w) { float4 r; r.x=x; r.y=y; r.z=z; r.w=w; return r; }
__device__ inline float2 make_float2(float x, float y) { float2 r; r.x=x; r.y=y; return r; }
__device__ inline float3 make_float3(float x, float y, float z) { float3 r; r.x=x; r.y=y; r.z=z; return r; }
__device__ unsigned long long atomicCAS(unsigned long long*, unsigned long long, unsigned long long);
__device__ unsigned int atomicCAS(unsigned int*, unsigned int, unsigned int);
__device__ long long __double_as_longlong(double);
__device__ double __longlong_as_double(long long);
__device__ float __int_as_float(int);
__device__ int __float_as_int(float);
__device__ unsigned __float_as_uint(float);
__device__ float __uint_as_float(unsigned);
#endif
#ifndef NULL
#define NULL __null
#endif
#ifndef VCG_SHIM_EXTRAS3
#define VCG_SHIM_EXTRAS3
/* Defang the host libc/libstdc++ headers kernels casually include: the shim
   is force-included first, so pre-defining the include guards turns them
   into no-ops (pinned container = pinned guard names), and the shim provides
   the small surface kernels actually use. */
#define _MATH_H 1
#define _GLIBCXX_MATH_H 1
#define _GLIBCXX_CMATH 1
#define _GLIBCXX_BITS_STD_ABS_H 1
#define _GLIBCXX_NUMERIC_LIMITS 1
#define _GLIBCXX_CSTDIO 1
#define _STDIO_H 1
#define _GLIBCXX_CSTDLIB 1
#define _STDLIB_H 1
#define _GLIBCXX_ALGORITHM 1
#define _GLIBCXX_CASSERT 1
#define _ASSERT_H 1
#define _GLIBCXX_CSTDINT 1
#define _GLIBCXX_CFLOAT 1
#define _FLOAT_H 1
#ifndef INFINITY
#define INFINITY   (__builtin_inff())
#endif
#ifndef NAN
#define NAN        (__builtin_nanf(""))
#endif
#define HUGE_VALF  (__builtin_huge_valf())
#define HUGE_VAL   (__builtin_huge_val())
#define M_PI       3.14159265358979323846
#define M_E        2.7182818284590452354
#define M_SQRT2    1.41421356237309504880
#define M_SQRT1_2  0.70710678118654752440
#define M_LN2      0.69314718055994530942
#define M_LN10     2.30258509299404568402
#define M_LOG2E    1.4426950408889634074
#define FLT_MAX    3.402823466e+38f
#define FLT_MIN    1.175494351e-38f
#define FLT_EPSILON 1.192092896e-07f
#define assert(x) ((void)0)
typedef struct _VCG_FILE FILE;
extern FILE* stderr;
extern FILE* stdout;
extern "C" {
  int fprintf(FILE*, const char*, ...);
  void* malloc(size_t);
  void free(void*);
  void exit(int);
  void abort(void);
}
typedef signed char int8_t;   typedef unsigned char uint8_t;
typedef short int16_t;        typedef unsigned short uint16_t;
typedef int int32_t;          typedef unsigned int uint32_t;
typedef long long int64_t;    typedef unsigned long long uint64_t;
#endif

/* double-named math (models compute norm statistics in double; the fragment
   models double at binary32 -- DOUBLE_MATH_AS_F32). Declarations only. */
extern __device__ __host__ double sqrt(double);
extern __device__ __host__ double rsqrt(double);
extern __device__ __host__ double exp(double);
extern __device__ __host__ double log(double);
extern __device__ __host__ double log1p(double);
extern __device__ __host__ double expm1(double);
extern __device__ __host__ double tanh(double);
extern __device__ __host__ double erf(double);
extern __device__ __host__ double pow(double, double);
extern __device__ __host__ double fma(double, double, double);
extern __device__ __host__ double fmax(double, double);
extern __device__ __host__ double fmin(double, double);

/* additional device intrinsics surfaced by the L2 zeroshot census */
extern __device__ float normcdff(float);      /* Gaussian CDF (exact GELU) */
extern __device__ float __fdividef(float, float);  /* fast approx division */
extern __device__ float __shfl_sync(unsigned mask, float var, int srcLane,
                                    int width = 32);
extern __device__ int   __shfl_sync(unsigned mask, int var, int srcLane,
                                    int width = 32);

/* integer + float min/max overloads (CUDA provides ::min/::max; without
   these clang typo-corrects min -> fminf and inserts float casts). */
extern __device__ __host__ int min(int, int);
extern __device__ __host__ int max(int, int);
extern __device__ __host__ unsigned int min(unsigned int, unsigned int);
extern __device__ __host__ unsigned int max(unsigned int, unsigned int);
extern __device__ __host__ long long min(long long, long long);
extern __device__ __host__ long long max(long long, long long);
extern __device__ __host__ float min(float, float);
extern __device__ __host__ float max(float, float);
