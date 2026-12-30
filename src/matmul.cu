#define TILE 32

// n must be a multiple of 32
extern "C" __global__ void matmul(int n, const float* a, const float* b, float* c) {
    __shared__ float ta[TILE][TILE];
    __shared__ float tb[TILE][TILE];

    int x = 2 * threadIdx.x, y = 2 * threadIdx.y; // my patch in the tile
    int row = blockIdx.y * TILE + y;
    int col = blockIdx.x * TILE + x;

    float s00 = 0, s01 = 0, s10 = 0, s11 = 0;
    for (int start = 0; start < n; start += TILE) {
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
                ta[y + i][x + j] = a[(row + i) * n + start + x + j];
                tb[y + i][x + j] = b[(start + y + i) * n + col + j];
            }
        __syncthreads();

        for (int k = 0; k < TILE; k++) {
            float a0 = ta[y][k], a1 = ta[y + 1][k];
            float b0 = tb[k][x], b1 = tb[k][x + 1];
            s00 += a0 * b0;  s01 += a0 * b1;
            s10 += a1 * b0;  s11 += a1 * b1;
        }
        __syncthreads();
    }
    c[row * n + col] = s00;        c[row * n + col + 1] = s01;
    c[(row + 1) * n + col] = s10;  c[(row + 1) * n + col + 1] = s11;
}