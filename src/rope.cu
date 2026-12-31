// RoPE: rotate pairs of numbers by an angle that depends on the token's position.
// Input layout: [tokens][heads][dim]. One block per head, one worker per pair.
// Pairs are (i, i + dim/2), the convention Hugging Face Llama weights use.

extern "C" __global__ void rope(int heads, int dim, float theta, const float* x, float* y) {
    int head = blockIdx.x;
    int pos = blockIdx.y; // which token
    int i = threadIdx.x;
    int half = dim / 2;

    if (i < half) {
        size_t offset = ((size_t)pos * heads + head) * dim;
        float angle = pos * powf(theta, -2.0f * i / dim);
        float c = cosf(angle), s = sinf(angle);
        float a = x[offset + i];
        float b = x[offset + i + half];
        y[offset + i] = a * c - b * s;
        y[offset + i + half] = b * c + a * s;
    }
}
