// backends/ixuca/kernels/indexing/periodic_row_dot_f32.cu
/**
 * @file periodic_row_dot_f32.cu
 * @brief IXUCA float kernel for periodic_row_dot with float32 positions.
 *
 * Iluvatar ivcore has no native FP64 arithmetic, so this variant reads
 * single-precision positions from InsightPeriodicRowsF32 and keeps all
 * interpolation and reduction math in float.
 */
#include "../../registry/ixuca_registry.h"
#include "insight/c_api/periodic_row_dot.h"
#include <cmath>
#include <cuda_runtime.h>

namespace {
template <bool Narrow>
__global__ void periodic_f32_kernel(InsightPeriodicRowsF32 b, float *out) {
  const float rows = static_cast<float>(b.rows);
  const auto *matrix = static_cast<const float *>(b.matrix);
  const unsigned lane = threadIdx.x % 32;
  constexpr int samples_per_block = Narrow ? 4 : 1;
  const unsigned first_thread = Narrow ? lane : threadIdx.x;
  const unsigned step = Narrow ? 32 : blockDim.x;
  const int64_t first =
      blockIdx.x * samples_per_block + (Narrow ? threadIdx.x / 32 : 0);
  const int64_t stride = gridDim.x * samples_per_block;
  for (int64_t i = first; i < b.count; i += stride) {
    const auto *interval = b.intervals ? b.intervals + i : nullptr;
    const auto count =
        interval ? static_cast<int64_t>(interval->count) : b.cols;
    float x = interval ? interval->position : b.positions[i];
    if (!count || !isfinite(x)) {
      if (!first_thread)
        out[i] = 0.0f;
      continue;
    }
    if (x < 0.0f || x >= rows) {
      x = fmodf(x, rows);
      if (x < 0.0f)
        x += rows;
      if (x >= rows)
        x = 0.0f;
    }
    const auto l = static_cast<int64_t>(x);
    const auto *a = matrix + l * b.cols + (interval ? interval->first : 0);
    const auto *h = l + 1 == b.rows ? a - l * b.cols : a + b.cols;
    const auto *w =
        static_cast<const float *>(b.weights) +
        (interval ? static_cast<int64_t>(interval->offset) : i * b.cols);
    const float f = x - static_cast<float>(l);
    float sum = 0.0f;
    // All lanes reducing this sample take the same branch.
    if (x == static_cast<float>(l)) {
      for (int64_t j = first_thread; j < count; j += step)
        sum += a[j] * w[j];
    } else {
      for (int64_t j = first_thread; j < count; j += step)
        sum += (a[j] + (h[j] - a[j]) * f) * w[j];
    }
    for (int d = 16; d; d /= 2)
      sum += __shfl_down_sync(0xffffffff, sum, d);
    if constexpr (Narrow) {
      if (!lane)
        out[i] = sum;
    } else {
      __shared__ float partial[4];
      if (!lane)
        partial[threadIdx.x / 32] = sum;
      __syncthreads();
      if (!threadIdx.x)
        out[i] = (partial[0] + partial[1]) + (partial[2] + partial[3]);
      if (i + stride < b.count)
        __syncthreads();
    }
  }
}

template <bool Narrow>
C_Status periodic_f32_gpu(void **inputs, void **outputs) {
  const auto &b = *static_cast<const InsightPeriodicRowsF32 *>(inputs[0]);
  const auto needed = Narrow ? (b.count - 1) / 4 + 1 : b.count;
  const auto blocks = static_cast<unsigned>(needed > 65535 ? 65535 : needed);
  periodic_f32_kernel<Narrow>
      <<<blocks, 128>>>(b, static_cast<float *>(outputs[0]));
  const auto err = cudaGetLastError();
  if (err != cudaSuccess) {
    gpu_set_last_error(cudaGetErrorString(err));
    return C_FAILED;
  }
  return C_SUCCESS;
}
} // namespace

REGISTER_IXUCA_KERNEL(periodic_row_dot_fpos, INSIGHT_DTYPE_F32,
                      periodic_f32_gpu<false>);
REGISTER_IXUCA_KERNEL(periodic_row_dot_narrow_fpos, INSIGHT_DTYPE_F32,
                      periodic_f32_gpu<true>);
