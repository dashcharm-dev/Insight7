// backends/cpu/kernels/indexing/row_lerp_dot.cpp
#include "../../registry/cpu_registry.h"
#include "common.h"
#include "insight/c_api/array.h"
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

C_Status row_lerp_dot_kernel_cpu(void **inputs, void **outputs) {
  InsightArray *out = static_cast<InsightArray *>(outputs[0]);
  InsightArray *matrix = static_cast<InsightArray *>(inputs[1]);
  InsightArray *lo = static_cast<InsightArray *>(inputs[2]);
  InsightArray *hi = static_cast<InsightArray *>(inputs[3]);
  InsightArray *frac = static_cast<InsightArray *>(inputs[4]);
  InsightArray *weights = static_cast<InsightArray *>(inputs[5]);
  if (!out || !matrix || !lo || !hi || !frac || !weights) {
    cpu_set_last_error("row_lerp_dot: null array pointer");
    return C_FAILED;
  }
  if (matrix->dtype != INSIGHT_DTYPE_F64 || frac->dtype != INSIGHT_DTYPE_F64 ||
      weights->dtype != INSIGHT_DTYPE_F64 || out->dtype != INSIGHT_DTYPE_F64) {
    cpu_set_last_error("row_lerp_dot: matrix, frac, weights, out must be f64");
    return C_FAILED;
  }
  if (lo->dtype != INSIGHT_DTYPE_I64 || hi->dtype != INSIGHT_DTYPE_I64) {
    cpu_set_last_error("row_lerp_dot: lo and hi must be int64");
    return C_FAILED;
  }
  const int64_t rows = matrix->dims[0];
  const int64_t cols = matrix->dims[1];
  const int64_t n = out->numel;
  if (n <= 0) {
    return C_SUCCESS;
  }
  if (lo->numel != n || hi->numel != n || frac->numel != n) {
    cpu_set_last_error("row_lerp_dot: lo, hi, frac length mismatch");
    return C_FAILED;
  }
  if (weights->ndim != 2 || weights->dims[0] != n || weights->dims[1] != cols) {
    cpu_set_last_error("row_lerp_dot: weights shape mismatch");
    return C_FAILED;
  }

  const double *mdata =
      static_cast<const double *>(matrix->data) + matrix->offset;
  const int64_t *lo_data = static_cast<const int64_t *>(lo->data) + lo->offset;
  const int64_t *hi_data = static_cast<const int64_t *>(hi->data) + hi->offset;
  const double *fdata = static_cast<const double *>(frac->data) + frac->offset;
  const double *wdata =
      static_cast<const double *>(weights->data) + weights->offset;
  double *odata = static_cast<double *>(out->data) + out->offset;
  const int64_t mstride0 = matrix->strides[0];
  const int64_t mstride1 = matrix->strides[1];
  const int64_t wstride0 = weights->strides[0];
  const int64_t wstride1 = weights->strides[1];
  const int64_t ostride = out->strides[0];

  int failed = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : failed)
#endif
  for (int64_t i = 0; i < n; ++i) {
    const int64_t l = lo_data[i];
    const int64_t h = hi_data[i];
    if (l < 0 || l >= rows || h < 0 || h >= rows) {
      failed = 1;
      continue;
    }
    const double f = fdata[i];
    const double *row_lo = mdata + l * mstride0;
    const double *row_hi = mdata + h * mstride0;
    const double *w = wdata + i * wstride0;
    double sum = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
      const double v_lo = row_lo[j * mstride1];
      const double v_hi = row_hi[j * mstride1];
      sum += (v_lo + (v_hi - v_lo) * f) * w[j * wstride1];
    }
    odata[i * ostride] = sum;
  }
  if (failed) {
    cpu_set_last_error("row_lerp_dot: row index out of bounds");
    return C_FAILED;
  }
  return C_SUCCESS;
}

#ifdef __cplusplus
}
#endif

REGISTER_CPU_KERNEL(row_lerp_dot, INSIGHT_DTYPE_F64, row_lerp_dot_kernel_cpu);
