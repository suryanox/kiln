#define TEAM 256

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

extern "C" __global__ void linear_fast(int in_dim, int out_dim, const float* x, const float* w, float* y) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    int t = threadIdx.x;

    float sum = 0.0f;
    for (int col = t; col < in_dim; col += 32)
        sum += x[(size_t)token * in_dim + col] * w[(size_t)row * in_dim + col];

    for (int half = 16; half > 0; half /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, half);
    if (t == 0) y[(size_t)token * out_dim + row] = sum;
}

extern "C" __global__ void gated(int in_dim, int out_dim, const float* x,
                                 const float* gate_w, const float* up_w, float* out) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    int t = threadIdx.x;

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

__device__ float reduce_warp(float sum) {
    for (int half = 16; half > 0; half /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, half);
    return sum;
}

__device__ float dot4(float4 x, char4 w) {
    return x.x * (signed char)w.x + x.y * (signed char)w.y
         + x.z * (signed char)w.z + x.w * (signed char)w.w;
}

template <typename W>
__device__ float dot_row(int in_dim, const float* x, const W* w) {
    float sum = 0.0f;
    for (int col = threadIdx.x; col < in_dim; col += 32)
        sum += x[col] * (float)w[col];
    return reduce_warp(sum);
}

__device__ float dot_row(int in_dim, const float* x, const signed char* w) {
    const float4* x4 = (const float4*)x;
    const char4* w4 = (const char4*)w;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < in_dim / 4; i += 32)
        sum += dot4(x4[i], w4[i]);
    return reduce_warp(sum);
}

extern "C" __global__ void linear_i8(int in_dim, int out_dim, const float* x,
                                     const signed char* w, const float* scale, float* y) {
    int row = blockIdx.x;
    int token = blockIdx.y;

    float sum = dot_row(in_dim, x + (size_t)token * in_dim, w + (size_t)row * in_dim);
    if (threadIdx.x == 0) y[(size_t)token * out_dim + row] = sum * scale[row];
}

extern "C" __global__ void gated_i8(int in_dim, int out_dim, const float* x,
                                    const signed char* gate_w, const float* gate_scale,
                                    const signed char* up_w, const float* up_scale, float* out) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    int t = threadIdx.x;

    const float4* x4 = (const float4*)(x + (size_t)token * in_dim);
    const char4* gate4 = (const char4*)(gate_w + (size_t)row * in_dim);
    const char4* up4 = (const char4*)(up_w + (size_t)row * in_dim);

    float gate = 0.0f, up = 0.0f;
    for (int i = t; i < in_dim / 4; i += 32) {
        float4 v = x4[i];
        gate += dot4(v, gate4[i]);
        up += dot4(v, up4[i]);
    }

    gate = reduce_warp(gate);
    up = reduce_warp(up);
    if (t == 0) {
        gate *= gate_scale[row];
        up *= up_scale[row];
        out[(size_t)token * out_dim + row] = gate / (1.0f + expf(-gate)) * up;
    }
}

extern "C" __global__ void qkv_f32(int in_dim, int q_dim, int kv_dim, const float* x,
                                   const float* qw, const float* kw, const float* vw,
                                   float* q, float* k, float* v) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    const float* w = qw;
    float* out = q;
    int dim = q_dim;
    if (row >= q_dim) {
        row -= q_dim;
        w = row < kv_dim ? kw : vw;
        out = row < kv_dim ? k : v;
        row %= kv_dim;
        dim = kv_dim;
    }
    float sum = dot_row(in_dim, x + (size_t)token * in_dim, w + (size_t)row * in_dim);
    if (threadIdx.x == 0) out[(size_t)token * dim + row] = sum;
}

extern "C" __global__ void qkv_i8(int in_dim, int q_dim, int kv_dim, const float* x,
                                  const signed char* qw, const signed char* kw, const signed char* vw,
                                  const float* qs, const float* ks, const float* vs,
                                  float* q, float* k, float* v) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    const signed char* w = qw;
    const float* scale = qs;
    float* out = q;
    int dim = q_dim;
    if (row >= q_dim) {
        row -= q_dim;
        w = row < kv_dim ? kw : vw;
        scale = row < kv_dim ? ks : vs;
        out = row < kv_dim ? k : v;
        row %= kv_dim;
        dim = kv_dim;
    }
    float sum = dot_row(in_dim, x + (size_t)token * in_dim, w + (size_t)row * in_dim);
    if (threadIdx.x == 0) out[(size_t)token * dim + row] = sum * scale[row];
}

extern "C" __global__ void silu_mul(int n, const float* gate, const float* up, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = g / (1.0f + expf(-g)) * up[i];
    }
}
