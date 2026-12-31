// Causal self-attention. One team (block) per (head, token).
// q:    [tokens][heads][dim]
// k, v: [tokens][kv_heads][dim]   (several query heads share one kv head)
// out:  [tokens][heads][dim]
#define TEAM 256        // must match block_dim
#define MAX_TOKENS 1024 // size of the shared score table

extern "C" __global__ void attention(int heads, int kv_heads, int dim,
                                     const float* q, const float* k, const float* v,
                                     float* out) {
    __shared__ float scores[MAX_TOKENS];
    __shared__ float part[TEAM];

    int head = blockIdx.x;
    int pos = blockIdx.y; // the token doing the looking
    int t = threadIdx.x;
    int kv_head = head / (heads / kv_heads);

    size_t q_at = ((size_t)pos * heads + head) * dim;
    size_t kv_step = (size_t)kv_heads * dim; // distance between two tokens in k and v
    size_t kv_at = (size_t)kv_head * dim;

    // 1. score this token against itself and every earlier one
    float biggest = -1e30f;
    for (int j = t; j <= pos; j += TEAM) {
        float dot = 0.0f;
        for (int d = 0; d < dim; d++)
            dot += q[q_at + d] * k[j * kv_step + kv_at + d];
        scores[j] = dot / sqrtf((float)dim);
        biggest = fmaxf(biggest, scores[j]);
    }

    // 2. softmax: find the biggest score (keeps exp from overflowing)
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
    __syncthreads(); // everyone has read part[0], safe to reuse

    part[t] = sum;
    __syncthreads();
    for (int half = TEAM / 2; half > 0; half /= 2) {
        if (t < half) part[t] += part[t + half];
        __syncthreads();
    }

    // 3. mix the values using those scores: one worker per output number
    if (t < dim) {
        float mixed = 0.0f;
        for (int j = 0; j <= pos; j++)
            mixed += scores[j] * v[j * kv_step + kv_at + t];
        out[q_at + t] = mixed / part[0];
    }
}
