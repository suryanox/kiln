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

__device__ float silu(float v) {
    return v / (1.0f + expf(-v));
}

__device__ float reduce_warp(float sum) {
    for (int half = 16; half > 0; half /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, half);
    return sum;
}

__device__ float half_to_float(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ float dot4(float4 x, char4 w) {
    return x.x * (signed char)w.x + x.y * (signed char)w.y
         + x.z * (signed char)w.z + x.w * (signed char)w.w;
}

__device__ float dot4(float4 x, ushort4 w) {
    return x.x * half_to_float(w.x) + x.y * half_to_float(w.y)
         + x.z * half_to_float(w.z) + x.w * half_to_float(w.w);
}

template <typename W4>
__device__ float dot_packed(int in_dim, const float* x, const W4* w4) {
    const float4* x4 = (const float4*)x;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < in_dim / 4; i += 32)
        sum += dot4(x4[i], w4[i]);
    return reduce_warp(sum);
}

template <typename W4>
__device__ float2 dot_packed_pair(int in_dim, const float* x, const W4* a4, const W4* b4) {
    const float4* x4 = (const float4*)x;
    float a = 0.0f, b = 0.0f;
    for (int i = threadIdx.x; i < in_dim / 4; i += 32) {
        float4 v = x4[i];
        a += dot4(v, a4[i]);
        b += dot4(v, b4[i]);
    }
    return make_float2(reduce_warp(a), reduce_warp(b));
}

__device__ float dot_row(int in_dim, const float* x, const float* w) {
    float sum = 0.0f;
    for (int col = threadIdx.x; col < in_dim; col += 32)
        sum += x[col] * w[col];
    return reduce_warp(sum);
}

__device__ float dot_row(int in_dim, const float* x, const unsigned short* w) {
    return dot_packed(in_dim, x, (const ushort4*)w);
}

__device__ float dot_row(int in_dim, const float* x, const signed char* w) {
    return dot_packed(in_dim, x, (const char4*)w);
}

template <typename W>
__device__ void dense(int in_dim, int out_dim, const float* x, const W* w, float* y) {
    int row = blockIdx.x;
    int token = blockIdx.y;

    float sum = dot_row(in_dim, x + (size_t)token * in_dim, w + (size_t)row * in_dim);
    if (threadIdx.x == 0) y[(size_t)token * out_dim + row] = sum;
}

extern "C" __global__ void linear_fast(int in_dim, int out_dim, const float* x, const float* w, float* y) {
    dense(in_dim, out_dim, x, w, y);
}

extern "C" __global__ void linear_f16(int in_dim, int out_dim, const float* x, const unsigned short* w, float* y) {
    dense(in_dim, out_dim, x, w, y);
}

extern "C" __global__ void linear_i8(int in_dim, int out_dim, const float* x,
                                     const signed char* w, const float* scale, float* y) {
    int row = blockIdx.x;
    int token = blockIdx.y;

    float sum = dot_row(in_dim, x + (size_t)token * in_dim, w + (size_t)row * in_dim);
    if (threadIdx.x == 0) y[(size_t)token * out_dim + row] = sum * scale[row];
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

    gate = reduce_warp(gate);
    up = reduce_warp(up);
    if (t == 0) out[(size_t)token * out_dim + row] = silu(gate) * up;
}

extern "C" __global__ void gated_f16(int in_dim, int out_dim, const float* x,
                                     const unsigned short* gate_w, const unsigned short* up_w, float* out) {
    int row = blockIdx.x;
    int token = blockIdx.y;

    float2 sum = dot_packed_pair(in_dim, x + (size_t)token * in_dim,
                                 (const ushort4*)(gate_w + (size_t)row * in_dim),
                                 (const ushort4*)(up_w + (size_t)row * in_dim));
    if (threadIdx.x == 0) out[(size_t)token * out_dim + row] = silu(sum.x) * sum.y;
}

extern "C" __global__ void gated_i8(int in_dim, int out_dim, const float* x,
                                    const signed char* gate_w, const float* gate_scale,
                                    const signed char* up_w, const float* up_scale, float* out) {
    int row = blockIdx.x;
    int token = blockIdx.y;

    float2 sum = dot_packed_pair(in_dim, x + (size_t)token * in_dim,
                                 (const char4*)(gate_w + (size_t)row * in_dim),
                                 (const char4*)(up_w + (size_t)row * in_dim));
    if (threadIdx.x == 0)
        out[(size_t)token * out_dim + row] = silu(sum.x * gate_scale[row]) * (sum.y * up_scale[row]);
}

template <typename W>
__device__ void qkv(int in_dim, int q_dim, int kv_dim, const float* x,
                    const W* qw, const W* kw, const W* vw,
                    float* q, float* k, float* v) {
    int row = blockIdx.x;
    int token = blockIdx.y;
    const W* w = qw;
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

extern "C" __global__ void qkv_f32(int in_dim, int q_dim, int kv_dim, const float* x,
                                   const float* qw, const float* kw, const float* vw,
                                   float* q, float* k, float* v) {
    qkv(in_dim, q_dim, kv_dim, x, qw, kw, vw, q, k, v);
}

extern "C" __global__ void qkv_f16(int in_dim, int q_dim, int kv_dim, const float* x,
                                   const unsigned short* qw, const unsigned short* kw, const unsigned short* vw,
                                   float* q, float* k, float* v) {
    qkv(in_dim, q_dim, kv_dim, x, qw, kw, vw, q, k, v);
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
    if (i < n) out[i] = silu(gate[i]) * up[i];
}
