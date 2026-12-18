__global__ void tanh_kernel(const float* X, float* Y, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        Y[idx] = tanhf(X[idx]);
    }
}
