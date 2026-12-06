#include <cuda.h>

// C = A * B, row-major flat buffers: A is M x K, B is K x N, C is M x N.
// One thread per output cell over the flat index
//   i = blockIdx.x * blockDim.x + threadIdx.x,  guarded by i < M * N,
// row r = i / N, column c = i % N, and the dot product accumulated
// SEQUENTIALLY over k = 0 .. K-1 in increasing order, so the float32
// rounding order matches the reference k-fold exactly.
//
// Safety argument encoded by the contract below:
//   * A and B are read-only for every thread and their accesses overlap
//     (a whole row of A / a whole column of B per thread), so each thread
//     holds an abstract shared READ fraction (`read`, a wildcard) on every
//     in-bounds cell of A and of B.  Wildcard read fractions are freely
//     splittable between threads and can never conflict, since no thread
//     writes A or B.  The same resource is repeated as a loop invariant so
//     it is available inside the k-loop.
//   * C is written at exactly one location per thread, C[\gtid], for which
//     the thread holds FULL (write) permission; the guard
//     `\gtid < \pointer_length(C)` both keeps the resource well defined and
//     makes the permission map injective (the identity on \gtid), so no two
//     threads ever touch the same cell of C: no write/write and no
//     read/write conflict.
//   * The index preconditions (non-null pointers, positive dimensions and
//     buffers at least M*K / K*N / M*N long) are exactly what the accesses
//     A[r*K+k], B[k*N+c] and C[i] need to stay in bounds.

/*@
  context get_local_size(0) == 256 && get_local_size(1) == 1 && get_local_size(2) == 1;
  context get_num_groups(0) > 0 && get_num_groups(1) == 1 && get_num_groups(2) == 1;
  context A != NULL && B != NULL && C != NULL;
  context M > 0 && N > 0 && K > 0;
  context \pointer_length(A) >= M * K;
  context \pointer_length(B) >= K * N;
  context \pointer_length(C) >= M * N;
  context (\forall* int j; 0 <= j && j < \pointer_length(A); Perm(A[j], read));
  context (\forall* int j; 0 <= j && j < \pointer_length(B); Perm(B[j], read));
  context \gtid < \pointer_length(C) ==> Perm(C[\gtid], 1\1);
@*/
__global__ void matmul(float* A, float* B, float* C, int M, int N, int K) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < M * N) {
    int r = i / N;
    int c = i % N;
    /*@
      assert 0 <= i && i < M * N;
      assert 0 <= c && c < N;
      assert 0 <= r && N * r + c == i;
      assert N * r < N * M;
      assert r < M;
      assert 0 <= r * K && r * K + K <= M * K;
    @*/
    float acc = 0.0f;
    /*@
      loop_invariant 0 <= k && k <= K;
      loop_invariant 0 <= c && c < N;
      loop_invariant 0 <= r * K && r * K + K <= M * K;
      loop_invariant A != NULL && B != NULL;
      loop_invariant \pointer_length(A) >= M * K;
      loop_invariant \pointer_length(B) >= K * N;
      loop_invariant (\forall* int j; 0 <= j && j < \pointer_length(A); Perm(A[j], read));
      loop_invariant (\forall* int j; 0 <= j && j < \pointer_length(B); Perm(B[j], read));
    @*/
    for (int k = 0; k < K; k++) {
      /*@
        assert 0 <= k * N && k * N + N <= K * N;
      @*/
      acc = acc + A[r * K + k] * B[k * N + c];
    }
    C[i] = acc;
  }
}
