#define TILE 32
#define P 4 

// n must be a multiple of 32
extern "C" __global__ void matmul(int n, const float* a, const float* b, float* c) {
    __shared__ float ta[TILE][TILE];
    __shared__ float tb[TILE][TILE];

    int x = P * threadIdx.x, y = P * threadIdx.y;
    int row = blockIdx.y * TILE + y;
    int col = blockIdx.x * TILE + x;

    float s[P][P] = {};
    for (int start = 0; start < n; start += TILE) {
        for (int i = 0; i < P; i++)
            for (int j = 0; j < P; j++) {
                ta[y + i][x + j] = a[(row + i) * n + start + x + j];
                tb[y + i][x + j] = b[(start + y + i) * n + col + j];
            }
        __syncthreads();

        for (int k = 0; k < TILE; k++) {
            float av[P], bv[P];
            for (int i = 0; i < P; i++) {
                av[i] = ta[y + i][k];
                bv[i] = tb[k][x + i];
            }
            for (int i = 0; i < P; i++)
                for (int j = 0; j < P; j++)
                    s[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < P; i++)
        for (int j = 0; j < P; j++)
            c[(row + i) * n + col + j] = s[i][j];
}