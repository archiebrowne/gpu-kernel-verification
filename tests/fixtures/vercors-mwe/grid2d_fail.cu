#include <cuda.h>
/*@
  context get_local_size(0) == 16 && get_local_size(1) == 16 && get_local_size(2) == 1;
  context get_num_groups(0) == 4 && get_num_groups(1) == 8 && get_num_groups(2) == 1;
  context C != NULL;
  context M == 128 && N == 64;
  context \pointer_length(C) >= 128 * 64;
  context Perm(C[get_global_id(1) * 64 + get_global_id(0)], 1\1);
@*/
__global__ void cellwrite(float* C, int M, int N) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r < 128 && c < 64) {
    C[r * 64 + c] = 0.0f;
  }
}
