#define TEAM 256
#define MAX_TOKENS 1024

__device__ void rotate(int pos, int dim, float theta, const float* x, float* y) {
    int i = threadIdx.x;
    int half = dim / 2;
    if (i >= half) return;
    float angle = pos * powf(theta, -2.0f * i / dim);
    float c = cosf(angle), s = sinf(angle);
    float a = x[i];
    float b = x[i + half];
    y[i] = a * c - b * s;
    y[i + half] = b * c + a * s;
}

extern "C" __global__ void rope_cache(const int* first, int heads, int kv_heads, int dim, float theta,
                                      const float* q_in, const float* k_in, const float* v_in,
                                      float* q_out, float* k_cache, float* v_cache) {
    int head = blockIdx.x;
    int token = blockIdx.y;
    int pos = *first + token;

    if (head < heads) {
        size_t at = ((size_t)token * heads + head) * dim;
        rotate(pos, dim, theta, q_in + at, q_out + at);
        return;
    }

    int kv_head = (head - heads) % kv_heads;
    size_t src = ((size_t)token * kv_heads + kv_head) * dim;
    size_t dst = ((size_t)pos * kv_heads + kv_head) * dim;

    if (head < heads + kv_heads) {
        rotate(pos, dim, theta, k_in + src, k_cache + dst);
    } else {
        for (int i = threadIdx.x; i < dim; i += 32)
            v_cache[dst + i] = v_in[src + i];
    }
}

extern "C" __global__ void attention_at(const int* first, int heads, int kv_heads, int dim,
                                        const float* q, const float* k, const float* v,
                                        float* out) {
    __shared__ float scores[MAX_TOKENS];
    __shared__ float part[TEAM];
    __shared__ float4 partial[TEAM];

    int head = blockIdx.x;
    int token = blockIdx.y;
    int pos = *first + token;
    int t = threadIdx.x;
    int kv_head = head / (heads / kv_heads);

    size_t q_at = ((size_t)token * heads + head) * dim;
    size_t kv_step = (size_t)kv_heads * dim;
    size_t kv_at = (size_t)kv_head * dim;

    const float4* q4 = (const float4*)(q + q_at);
    float biggest = -1e30f;
    for (int j = t; j <= pos; j += TEAM) {
        const float4* k4 = (const float4*)(k + j * kv_step + kv_at);
        float dot = 0.0f;
        for (int d = 0; d < dim / 4; d++) {
            float4 a = q4[d];
            float4 b = k4[d];
            dot += a.x * b.x;
            dot += a.y * b.y;
            dot += a.z * b.z;
            dot += a.w * b.w;
        }
        scores[j] = dot / sqrtf((float)dim);
        biggest = fmaxf(biggest, scores[j]);
    }

    part[t] = biggest;
    __syncthreads();
    for (int half = TEAM / 2; half > 0; half /= 2) {
        if (t < half) part[t] = fmaxf(part[t], part[t + half]);
        __syncthreads();
    }
    biggest = part[0];

    float sum = 0.0f;
    for (int j = t; j <= pos; j += TEAM) {
        scores[j] = expf(scores[j] - biggest);
        sum += scores[j];
    }
    __syncthreads();

    part[t] = sum;
    __syncthreads();
    for (int half = TEAM / 2; half > 0; half /= 2) {
        if (t < half) part[t] += part[t + half];
        __syncthreads();
    }

    const float4* v4 = (const float4*)(v + kv_at);
    int width = dim / 4;
    int lanes = TEAM / width;
    float4 mixed = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = t / width; j <= pos; j += lanes) {
        float4 value = v4[j * kv_step / 4 + t % width];
        mixed.x += scores[j] * value.x;
        mixed.y += scores[j] * value.y;
        mixed.z += scores[j] * value.z;
        mixed.w += scores[j] * value.w;
    }
    partial[t] = mixed;
    __syncthreads();

    if (t < dim) {
        const float* sums = (const float*)partial;
        float total = 0.0f;
        for (int lane = 0; lane < lanes; lane++)
            total += sums[lane * dim + t];
        out[q_at + t] = total / part[0];
    }
}
