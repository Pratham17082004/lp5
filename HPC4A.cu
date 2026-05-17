#include <iostream>
#include <cuda_runtime.h>

using namespace std;

__global__ void vectorAdd(int *a, int *b, int *c, int n){

    int i = threadIdx.x;

    if(i < n){
        c[i] = a[i] + b[i];
    }
}

int main(){

    int n = 5;

    int a[n] = {1,2,3,4,5};
    int b[n] = {5,4,3,2,1};
    int c[n];

    int *d_a, *d_b, *d_c;

    int size = n * sizeof(int);

    // allocate GPU memory
    cudaMalloc((void**)&d_a, size);
    cudaMalloc((void**)&d_b, size);
    cudaMalloc((void**)&d_c, size);

    // copy CPU -> GPU
    cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size, cudaMemcpyHostToDevice);

    // launch kernel
    vectorAdd<<<1, n>>>(d_a, d_b, d_c, n);

    // copy GPU -> CPU
    cudaMemcpy(c, d_c, size, cudaMemcpyDeviceToHost);

    cout << "Result:\n";

    for(int i = 0; i < n; i++){
        cout << c[i] << " ";
    }

    // free GPU memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return 0;
}