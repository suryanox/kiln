#define TEAM 256 // must match block_dim

// h = a + b and y = RMSNorm(h) in one launch. h is kept for the next residual add.
extern "C" __global__ void add_rmsnorm(int dim, float eps, const float* a, const float* b,
                                       const float* w, float* h, float* y) {
    __shared__ float part[TEAM];
    int row = blockIdx.x;
    int t = threadIdx.x;
    size_t offset = (size_t)row * dim;

    float sum = 0.0f;
    for (int i = t; i < dim; i += TEAM) {
        float v = a[offset + i] + b[offset + i];
        h[offset + i] = v;
        sum += v * v;
    }

    part[t] = sum;
    __syncthreads();
    for (int half = TEAM / 2; half > 0; half /= 2) {
        if (t < half) part[t] += part[t + half];
        __syncthreads();
    }

    float inv = 1.0f / sqrtf(part[0] / dim + eps);
    for (int i = t; i < dim; i += TEAM)
        y[offset + i] = h[offset + i] * inv * w[i];
}

// RMSNorm: y = x / sqrt(mean(x^2) + eps) * w
// One team (block) per row, one row per token.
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
