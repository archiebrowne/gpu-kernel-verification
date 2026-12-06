// MWE: `\pointer_length` inside a permission quantifier range crashes
// VerCors 2.4.0 deterministically (BlameUnreachable in Silicon's blame
// handling). The twin file ptrlen_ok.cu differs ONLY in that range
// (literal `n` instead of `\pointer_length(A)`) and verifies.
//   vercors ptrlen_crash.cu   -> "VerCors has crashed"
//   vercors ptrlen_ok.cu      -> "Verification completed successfully."
#include <cuda.h>
/*@
  context get_local_size(0) == 256 && get_local_size(1) == 1 && get_local_size(2) == 1;
  context get_num_groups(0) > 0 && get_num_groups(1) == 1 && get_num_groups(2) == 1;
  context A != NULL && C != NULL;
  context n > 0;
  context \pointer_length(A) >= n && \pointer_length(C) >= n;
  context (\forall* int j; 0 <= j && j < \pointer_length(A); Perm(A[j], read));
  context \gtid < n ==> Perm(C[\gtid], 1\1);
@*/
__global__ void copyish(float* A, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        C[i] = A[i];
    }
}
