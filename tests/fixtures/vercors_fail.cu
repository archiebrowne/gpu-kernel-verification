// Known-bad fixture for the SAFETY axis: identical to relu_pass.cu except
// the contract grants only a READ fraction (1\2) on `out`, so the store is
// an insufficient-permission verification failure. Expected: translator EMIT
// (valid attempt), VerCors verdict not successful.
#include <cuda.h>

/*@
  context get_local_size(0) == 256 && get_local_size(1) == 1 && get_local_size(2) == 1;
  context get_num_groups(0) > 0 && get_num_groups(1) == 1 && get_num_groups(2) == 1;
  context x != NULL && out != NULL;
  context \pointer_length(x) >= n && \pointer_length(out) >= n;
  context \gtid < n ==> (Perm(x[\gtid], 1\2) ** Perm(out[\gtid], 1\2));
@*/
__global__ void relu_kernel(float *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        out[i] = v > 0.0f ? v : 0.0f;
    }
}
