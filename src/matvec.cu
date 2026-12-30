// Matrix x vector: one worker per row. Result is multiplied by `scale`.
template <typename T>
__device__ void matvec(int n, float scale, const T* w, const float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        float sum = 0.0f;
        for (int col = 0; col < n; col++)
            sum += (float)w[(size_t)row * n + col] * x[col];
        y[row] = sum * scale;
    }
}

// weights as 4-byte floats
extern "C" __global__ void matvec_f32(int n, float scale, const float* w, const float* x, float* y) {
    matvec(n, scale, w, x, y);
}

// weights as 1-byte integers
extern "C" __global__ void matvec_i8(int n, float scale, const signed char* w, const float* x, float* y) {
    matvec(n, scale, w, x, y);
}
