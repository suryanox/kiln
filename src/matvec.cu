// Matrix x vector: one team (block) per row. Each row has its own scale.
#define TEAM 256 // must match block_dim

template <typename T>
__device__ void matvec(int n, const float* scale, const T* w, const float* x, float* y) {
    __shared__ float part[TEAM];
    int row = blockIdx.x;
    int t = threadIdx.x;

    // neighbouring workers read neighbouring columns
    float sum = 0.0f;
    for (int col = t; col < n; col += TEAM)
        sum += (float)w[(size_t)row * n + col] * x[col];

    // combine the parts: 256 -> 128 -> 64 ... -> 1
    part[t] = sum;
    __syncthreads();
    for (int half = TEAM / 2; half > 0; half /= 2) {
        if (t < half) part[t] += part[t + half];
        __syncthreads();
    }
    if (t == 0) y[row] = part[0] * scale[row];
}

// weights as 4-byte floats
extern "C" __global__ void matvec_f32(int n, const float* scale, const float* w, const float* x, float* y) {
    matvec(n, scale, w, x, y);
}

// weights as 1-byte integers
extern "C" __global__ void matvec_i8(int n, const float* scale, const signed char* w, const float* x, float* y) {
    matvec(n, scale, w, x, y);
}
