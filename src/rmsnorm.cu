// RMSNorm: y = x / sqrt(mean(x^2) + eps) * w
// One team (block) per row, one row per token.
#define TEAM 256 // must match block_dim

extern "C" __global__ void rmsnorm(int dim, float eps, const float* x, const float* w, float* y) {
    __shared__ float part[TEAM];
    int row = blockIdx.x;
    int t = threadIdx.x;
    size_t offset = (size_t)row * dim;

    // each worker squares and adds its share of the row
    float sum = 0.0f;
    for (int i = t; i < dim; i += TEAM)
        sum += x[offset + i] * x[offset + i];

    // combine the parts: 256 -> 128 -> 64 ... -> 1
    part[t] = sum;
    __syncthreads();
    for (int half = TEAM / 2; half > 0; half /= 2) {
        if (t < half) part[t] += part[t + half];
        __syncthreads();
    }

    // every worker reads the total and scales its own numbers
    float inv = 1.0f / sqrtf(part[0] / dim + eps);
    for (int i = t; i < dim; i += TEAM)
        y[offset + i] = x[offset + i] * inv * w[i];
}
