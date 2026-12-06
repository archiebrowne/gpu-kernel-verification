#include <cuda.h>
/*@
  context get_local_size(0) == 256 && get_local_size(1) == 1 && get_local_size(2) == 1;
  context get_num_groups(0) > 0 && get_num_groups(1) == 1 && get_num_groups(2) == 1;
  context C != NULL;
  context M == 128 && N == 64;
  context \pointer_length(C) >= 128 * 64;
  context \gtid < 128 ==> (\forall* int j; 0 <= j && j < 64; Perm(C[\gtid * 64 + j], 1\1));
@*/
__global__ void rowwrite(float* C, int M, int N) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < M) {
    /*@
      loop_invariant 0 <= c && c <= 64;
      loop_invariant r < 128;
      loop_invariant (\forall* int j; 0 <= j && j < 64; Perm(C[r * 64 + j], 1\1));
    @*/
    for (int c = 0; c < N; c++) {
      C[r * 64 + c] = 0.0f;
    }
  }
}
