#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define GRID_L 8
#define NSITES 64
#define NMODES 128
#define NE 56
#define NUP 28
#define NDN 28
#define CH 32
#define D_BF 16
#define NBLOCKS 4
#define KSIZE 3

#define CUDA_CHECK(stmt)                                                       \
  do {                                                                         \
    cudaError_t err = (stmt);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__,                   \
              cudaGetErrorString(err));                                        \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#define CUBLAS_CHECK(stmt)                                                     \
  do {                                                                         \
    cublasStatus_t st = (stmt);                                                \
    if (st != CUBLAS_STATUS_SUCCESS) {                                         \
      fprintf(stderr, "cuBLAS %s:%d status %d\n", __FILE__, __LINE__, (int)st);\
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#define CUSOLVER_CHECK(stmt)                                                   \
  do {                                                                         \
    cusolverStatus_t st = (stmt);                                              \
    if (st != CUSOLVER_STATUS_SUCCESS) {                                       \
      fprintf(stderr, "cuSOLVER %s:%d status %d\n", __FILE__, __LINE__,        \
              (int)st);                                                        \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
