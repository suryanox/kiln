// The two kernels needed for the feed-forward block.
#define TEAM 256 // must match block_dim for `linear`

// y = x * w^T   x: [tokens][in_dim]  w: [out_dim][in_dim]  y: [tokens][out_dim]
// One team (block) per output number.
extern "C" __global__ void linear(int in_dim, int out_dim, const float* x, const float* w, float* y) {
    __shared__ float part[TEAM];
    int row = blockIdx.x;
    int token = blockIdx.y;
    int t = threadIdx.x;

    float sum = 0.0f;
    for (int col = t; col < in_dim; col += TEAM)
        sum += x[(size_t)token * in_dim + col] * w[(size_t)row * in_dim + col];

    part[t] = sum;
    __syncthreads();
    for (int half = TEAM / 2; half > 0; half /= 2) {
        if (t < half) part[t] += part[t + half];
        __syncthreads();
    }
    if (t == 0) y[(size_t)token * out_dim + row] = part[0];
}

// Same sum as `linear`, but one warp (32 workers) per output number.
// Warps can swap values directly, so no shared memory or waiting at barriers.
extern "C" __global__ void linear_fast(int in_dim, int out_dim, const float* x, const float* w, float* y) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    int t = threadIdx.x; // 0..31, block_dim must be 32

    float sum = 0.0f;
    for (int col = t; col < in_dim; col += 32)
        sum += x[(size_t)token * in_dim + col] * w[(size_t)row * in_dim + col];

    for (int half = 16; half > 0; half /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, half);
    if (t == 0) y[(size_t)token * out_dim + row] = sum;
}

// gate, up and SiLU in one launch: out = SiLU(x * gate_w^T) * (x * up_w^T)
// One warp (32 workers) per output number.
extern "C" __global__ void gated(int in_dim, int out_dim, const float* x,
                                 const float* gate_w, const float* up_w, float* out) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    int t = threadIdx.x; // 0..31, block_dim must be 32

    float gate = 0.0f, up = 0.0f;
    for (int col = t; col < in_dim; col += 32) {
        float v = x[(size_t)token * in_dim + col];
        gate += v * gate_w[(size_t)row * in_dim + col];
        up += v * up_w[(size_t)row * in_dim + col];
    }

    for (int half = 16; half > 0; half /= 2) {
        gate += __shfl_down_sync(0xffffffff, gate, half);
        up += __shfl_down_sync(0xffffffff, up, half);
    }
    if (t == 0) out[(size_t)token * out_dim + row] = gate / (1.0f + expf(-gate)) * up;
}

// `linear_fast` with int8 weights: 1 byte read per weight instead of 4.
// Each row has its own scale, applied once after the sum.
extern "C" __global__ void linear_i8(int in_dim, int out_dim, const float* x,
                                     const signed char* w, const float* scale, float* y) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    int t = threadIdx.x; // 0..31, block_dim must be 32

    float sum = 0.0f;
    for (int col = t; col < in_dim; col += 32)
        sum += x[(size_t)token * in_dim + col] * (float)w[(size_t)row * in_dim + col];

    for (int half = 16; half > 0; half /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, half);
    if (t == 0) y[(size_t)token * out_dim + row] = sum * scale[row];
}

// `gated` with int8 weights
extern "C" __global__ void gated_i8(int in_dim, int out_dim, const float* x,
                                    const signed char* gate_w, const float* gate_scale,
                                    const signed char* up_w, const float* up_scale, float* out) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    int t = threadIdx.x;

    float gate = 0.0f, up = 0.0f;
    for (int col = t; col < in_dim; col += 32) {
        float v = x[(size_t)token * in_dim + col];
        gate += v * (float)gate_w[(size_t)row * in_dim + col];
        up += v * (float)up_w[(size_t)row * in_dim + col];
    }

    for (int half = 16; half > 0; half /= 2) {
        gate += __shfl_down_sync(0xffffffff, gate, half);
        up += __shfl_down_sync(0xffffffff, up, half);
    }
    if (t == 0) {
        gate *= gate_scale[row];
        up *= up_scale[row];
        out[(size_t)token * out_dim + row] = gate / (1.0f + expf(-gate)) * up;
    }
}

// out = SiLU(gate) * up, one worker per number
extern "C" __global__ void silu_mul(int n, const float* gate, const float* up, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = g / (1.0f + expf(-g)) * up[i];
    }
}
