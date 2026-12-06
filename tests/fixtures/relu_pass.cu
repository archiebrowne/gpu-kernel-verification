// Known-good fixture: in-fragment ReLU, one thread per element, annotated in
// the VerCors 2.4.0 GPGPU idiom (cf. examples/concepts/gpgpu/
// simple_vector_cuda.cu): the OpenCL builtins get_local_size/get_num_groups
// for the launch dims (blockDim/gridDim in the SPEC are not tied to the
// launch bounds and always fail verification), a concrete block size, the
// built-in \gtid, and fractional guarded permissions.
// Body is the NaN-AWARE nested ternary (propagates NaN, maps -0.0 to +0.0):
// the campaign's semantic bar is UNCONDITIONAL bit-equality, and this is the
// pre-bridged form (`bridge_ite_nan`) loom_solve closes without a guard.
// Expected: translator EMIT, Lean elaboration OK (loom_solve proves the
// 1-per-thread contract). CAVEAT: on the pinned binary Z3 decides this
// contract INTERMITTENTLY (~half of runs pass; the rest fail
// insufficient-permission or crash in blame handling) -- the stable VerCors
// pass case is vercors_pass.cu (2-per-thread, \gtid*2-strided), which
// loom_solve conversely cannot prove. Do not use this file for a test that
// requires a deterministic VerCors PASS.
#include <cuda.h>

/*@
  context get_local_size(0) == 256 && get_local_size(1) == 1 && get_local_size(2) == 1;
  context get_num_groups(0) > 0 && get_num_groups(1) == 1 && get_num_groups(2) == 1;
  context x != NULL && out != NULL;
  context \pointer_length(x) >= n && \pointer_length(out) >= n;
  context \gtid < n ==> (Perm(x[\gtid], 1\2) ** Perm(out[\gtid], 1\1));
@*/
__global__ void relu_kernel(float *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        out[i] = v > 0.0f ? v : (v != v ? v : 0.0f);
    }
}
