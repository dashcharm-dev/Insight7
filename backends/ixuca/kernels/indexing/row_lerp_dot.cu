// backends/cuda/kernels/indexing/row_lerp_dot.cu
#include "../../registry/ixuca_registry.h"
#include "insight/c_api/array.h"
#include <cuda_runtime.h>

namespace {

__global__ void
row_lerp_dot_kernel(const double *matrix, const int64_t *lo, const int64_t *hi,
                    const double *frac, const double *weights, double *out,
                    int64_t n, int64_t cols, int64_t mstride0, int64_t mstride1,
                    int64_t wstride0, int64_t wstride1, int64_t moffset,
                    int64_t woffset, int64_t ooffset, int64_t ostride) {
  const int64_t i = static_cast<int64_t>(blockIdx.x);
  if (i >= n) {
    return;
  }
  const int64_t l = lo[i];
  const int64_t h = hi[i];
  const double f = frac[i];
  const double *row_lo = matrix + moffset + l * mstride0;
  const double *row_hi = matrix + moffset + h * mstride0;
  const double *w = weights + woffset + i * wstride0;
  __shared__ double partial[128];
  double sum = 0.0;
  for (int64_t j = threadIdx.x; j < cols; j += blockDim.x) {
    const double v_lo = row_lo[j * mstride1];
    const double v_hi = row_hi[j * mstride1];
    sum += (v_lo + (v_hi - v_lo) * f) * w[j * wstride1];
  }
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out[ooffset + i * ostride] = partial[0];
  }
}

} // namespace

extern "C" {

C_Status row_lerp_dot_kernel_gpu(void **inputs, void **outputs) {
  InsightArray *out = static_cast<InsightArray *>(outputs[0]);
  InsightArray *matrix = static_cast<InsightArray *>(inputs[1]);
  InsightArray *lo = static_cast<InsightArray *>(inputs[2]);
  InsightArray *hi = static_cast<InsightArray *>(inputs[3]);
  InsightArray *frac = static_cast<InsightArray *>(inputs[4]);
  InsightArray *weights = static_cast<InsightArray *>(inputs[5]);
  if (!out || !matrix || !lo || !hi || !frac || !weights) {
    gpu_set_last_error("row_lerp_dot: null array pointer");
    return C_FAILED;
  }
  if (matrix->dtype != INSIGHT_DTYPE_F64 || frac->dtype != INSIGHT_DTYPE_F64 ||
      weights->dtype != INSIGHT_DTYPE_F64 || out->dtype != INSIGHT_DTYPE_F64) {
    gpu_set_last_error("row_lerp_dot: matrix, frac, weights, out must be f64");
    return C_FAILED;
  }
  if (lo->dtype != INSIGHT_DTYPE_I64 || hi->dtype != INSIGHT_DTYPE_I64) {
    gpu_set_last_error("row_lerp_dot: lo and hi must be int64");
    return C_FAILED;
  }
  const int64_t cols = matrix->dims[1];
  const int64_t n = out->numel;
  if (n <= 0) {
    return C_SUCCESS;
  }
  if (lo->numel != n || hi->numel != n || frac->numel != n) {
    gpu_set_last_error("row_lerp_dot: lo, hi, frac length mismatch");
    return C_FAILED;
  }
  if (weights->ndim != 2 || weights->dims[0] != n || weights->dims[1] != cols) {
    gpu_set_last_error("row_lerp_dot: weights shape mismatch");
    return C_FAILED;
  }

  const int threads = 128;
  const int blocks = static_cast<int>(n);
  row_lerp_dot_kernel<<<blocks, threads>>>(
      static_cast<const double *>(matrix->data),
      static_cast<const int64_t *>(lo->data) + lo->offset,
      static_cast<const int64_t *>(hi->data) + hi->offset,
      static_cast<const double *>(frac->data) + frac->offset,
      static_cast<const double *>(weights->data),
      static_cast<double *>(out->data), n, cols, matrix->strides[0],
      matrix->strides[1], weights->strides[0], weights->strides[1],
      matrix->offset, weights->offset, out->offset, out->strides[0]);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    gpu_set_last_error(cudaGetErrorString(err));
    return C_FAILED;
  }
  return C_SUCCESS;
}

} // extern "C"

REGISTER_IXUCA_KERNEL(row_lerp_dot, INSIGHT_DTYPE_F64, row_lerp_dot_kernel_gpu);
