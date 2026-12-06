// Known-good fixture for the SAFETY axis: ReLU, TWO elements per thread, in
// the idiom that verifies STABLY on the pinned VerCors 2.4.0 binary (mirrors
// examples/concepts/gpgpu/simple_vector_cuda.cu): get_local_size/
// get_num_groups launch pins, \gtid*2-strided guarded fractional permissions.
// Empirically, the 1-per-thread `\gtid < n ==> Perm(...)` form is decided
// intermittently by Z3 (passes ~half the time); the strided form has been
// 100% stable. NOTE: loom_solve cannot prove the 2-per-thread Lean contract
// (its auto-invariant assumes one element per gid), so this fixture is used
// only for the VerCors PASS self-test; relu_pass.cu remains the
// Lean-provable candidate.
// Expected: VerCors "Verification completed successfully." (every run).
#include <cuda.h>

/*@
  context get_local_size(0) == 256 && get_local_size(1) == 1 && get_local_size(2) == 1;
  context get_num_groups(0) > 0 && get_num_groups(1) == 1 && get_num_groups(2) == 1;
  context x != NULL && out != NULL;
  context \pointer_length(x) >= n && \pointer_length(out) >= n;
  context \gtid*2 < n ==> (Perm(x[\gtid*2], 1\2) ** Perm(out[\gtid*2], 1\1));
  context \gtid*2+1 < n ==> (Perm(x[\gtid*2+1], 1\2) ** Perm(out[\gtid*2+1], 1\1));
@*/
__global__ void relu_kernel(float *x, float *out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (2*tid < n) {
        float v = x[2*tid];
        out[2*tid] = v > 0.0f ? v : 0.0f;
    }
    if (2*tid+1 < n) {
        float w = x[2*tid+1];
        out[2*tid+1] = w > 0.0f ? w : 0.0f;
    }
}
