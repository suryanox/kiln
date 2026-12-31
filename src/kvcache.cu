// Kernels for the KV cache. `first` is how many tokens came before this batch.
#define TEAM 256        // must match block_dim for `attention_at`
#define MAX_TOKENS 1024 // size of the shared score table and of the cache

// copy new keys or values to the end of the cache
extern "C" __global__ void append(int n, int offset, const float* src, float* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[offset + i] = src[i];
}

// RoPE for tokens that start at position `first`
extern "C" __global__ void rope_at(int first, int heads, int dim, float theta, const float* x, float* y) {
    int head = blockIdx.x;
    int token = blockIdx.y;
    int i = threadIdx.x;
    int half = dim / 2;

    if (i < half) {
        size_t offset = ((size_t)token * heads + head) * dim;
        float angle = (first + token) * powf(theta, -2.0f * i / dim);
        float c = cosf(angle), s = sinf(angle);
        float a = x[offset + i];
        float b = x[offset + i + half];
        y[offset + i] = a * c - b * s;
        y[offset + i + half] = b * c + a * s;
    }
}

// q and out hold only the new tokens; k and v hold every token so far
extern "C" __global__ void attention_at(int first, int heads, int kv_heads, int dim,
                                        const float* q, const float* k, const float* v,
                                        float* out) {
    __shared__ float scores[MAX_TOKENS];
    __shared__ float part[TEAM];

    int head = blockIdx.x;
    int token = blockIdx.y;
    int pos = first + token;
    int t = threadIdx.x;
    int kv_head = head / (heads / kv_heads);

    size_t q_at = ((size_t)token * heads + head) * dim;
    size_t kv_step = (size_t)kv_heads * dim;
    size_t kv_at = (size_t)kv_head * dim;

    float biggest = -1e30f;
    for (int j = t; j <= pos; j += TEAM) {
        float dot = 0.0f;
        for (int d = 0; d < dim; d++)
            dot += q[q_at + d] * k[j * kv_step + kv_at + d];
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

    if (t < dim) {
        float mixed = 0.0f;
        for (int j = 0; j <= pos; j++)
            mixed += scores[j] * v[j * kv_step + kv_at + t];
        out[q_at + t] = mixed / part[0];
    }
}
