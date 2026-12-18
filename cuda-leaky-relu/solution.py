__global__ void leaky_relu(const float* X, float* Y, int N, float alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float val = X[idx];
        Y[idx] = (val > 0.0f) ? val : alpha * val;
    }
}
