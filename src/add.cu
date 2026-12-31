// out = a + b, used to add each block's input back to its output
extern "C" __global__ void add(int n, const float* a, const float* b, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
