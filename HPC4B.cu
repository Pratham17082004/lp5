#include <iostream>
#include <cuda_runtime.h>

using namespace std;

#define N 2

__global__ void matrixMul(int a[N][N],
                          int b[N][N],
                          int c[N][N]){

    int row = threadIdx.y;
    int col = threadIdx.x;

    int sum = 0;

    for(int k = 0; k < N; k++){
        sum += a[row][k] * b[k][col];
    }

    c[row][col] = sum;
}

int main(){

    int a[N][N] = {
        {1,2},
        {3,4}
    };

    int b[N][N] = {
        {5,6},
        {7,8}
    };

    int c[N][N];

    int (*d_a)[N], (*d_b)[N], (*d_c)[N];

    int size = N * N * sizeof(int);

    cudaMalloc((void**)&d_a, size);
    cudaMalloc((void**)&d_b, size);
    cudaMalloc((void**)&d_c, size);

    cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size, cudaMemcpyHostToDevice);

    dim3 threads(N, N);

    matrixMul<<<1, threads>>>(d_a, d_b, d_c);

    cudaMemcpy(c, d_c, size, cudaMemcpyDeviceToHost);

    cout << "Result Matrix:\n";

    for(int i = 0; i < N; i++){

        for(int j = 0; j < N; j++){
            cout << c[i][j] << " ";
        }

        cout << endl;
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return 0;
}