#define TILE 16

// n must be a multiple of 16
extern "C" __global__ void matmul(int n, const float* a, const float* b, float* c) {
    __shared__ float ta[TILE][TILE]; // the team's shared table
    __shared__ float tb[TILE][TILE];

    int x = threadIdx.x, y = threadIdx.y;
    int row = blockIdx.y * TILE + y;
    int col = blockIdx.x * TILE + x;

    float sum = 0.0f;
    for (int start = 0; start < n; start += TILE) {
        ta[y][x] = a[row * n + start + x];   // each worker fetches one from A
        tb[y][x] = b[(start + y) * n + col]; // and one from B
        __syncthreads();                     // wait until the table is full

        for (int k = 0; k < TILE; k++)
            sum += ta[y][k] * tb[k][x];
        __syncthreads();                     // wait before refilling it
    }
    c[row * n + col] = sum;
}