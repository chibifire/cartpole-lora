// Prelude for LeanSlang-generated CUDA kernels (train_kernels.cuh).
#pragma once
template <typename T> struct StructuredBuffer {
  T* data;
  __host__ __device__ StructuredBuffer(T* p) : data(p) {}
  __device__ T& operator[](size_t i) const { return data[i]; }
};
template <typename T> struct RWStructuredBuffer {
  T* data;
  __host__ __device__ RWStructuredBuffer(T* p) : data(p) {}
  __device__ T& operator[](size_t i) const { return data[i]; }
};
template <typename T, int N> struct FixedArray {
  T elems[N];
  __device__ T& operator[](size_t i) { return elems[i]; }
  __device__ const T& operator[](size_t i) const { return elems[i]; }
};
__device__ inline float F32_fma(float a, float b, float c) { return fmaf(a, b, c); }
__device__ inline float F32_sqrt(float a) { return sqrtf(a); }
__device__ inline float F32_rsqrt(float a) { return rsqrtf(a); }
