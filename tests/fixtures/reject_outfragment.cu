// Known-bad fixture: OUT OF FRAGMENT. Uses a `while` loop, which the
// translator refuses by design (docs/CUDA-FRAGMENT.md section 14). Expected:
// translator REJECT -> IMPORT_FAILED TRANSLATE_REFUSED, round consumed but
// no valid attempt.
#include <cuda.h>

/*@
  context_everywhere blockDim.y == 1 && blockDim.z == 1
                  && gridDim.y == 1 && gridDim.z == 1;
  context_everywhere x != NULL && out != NULL;
  context_everywhere n <= \pointer_length(x) && n <= \pointer_length(out);
  context blockIdx.x * blockDim.x + threadIdx.x < n
            ==> Perm({: x[blockIdx.x * blockDim.x + threadIdx.x] :}, read);
  context blockIdx.x * blockDim.x + threadIdx.x < n
            ==> Perm({: out[blockIdx.x * blockDim.x + threadIdx.x] :}, write);
@*/
__global__ void relu_while_kernel(const float *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    while (i < n) {
        float v = x[i];
        out[i] = fmaxf(v, 0.0f);
        i = i + n;   // single trip in disguise; still a while loop
    }
}
