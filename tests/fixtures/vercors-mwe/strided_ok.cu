#include <cuda.h>
/*@
  context get_local_size(0) == 256 && get_local_size(1) == 1 && get_local_size(2) == 1;
  context get_num_groups(0) > 0 && get_num_groups(1) == 1 && get_num_groups(2) == 1;
  context C != NULL;
  context \pointer_length(C) >= 128 * 64;
  context \gtid < 128 ==> Perm(C[\gtid * 64], 1\1);
@*/
__global__ void stridewrite(float* C) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 128) {
    C[i * 64] = 0.0f;
  }
}
