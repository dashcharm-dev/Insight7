#include "insight/c_api/periodic_row_dot.h"
#include "../../registry/cpu_registry.h"

#include <cmath>

namespace {
template <class T> C_Status periodic_cpu(void **inputs, void **outputs) {
  const auto &b = *static_cast<const InsightPeriodicRows *>(inputs[0]);
  const auto *matrix = static_cast<const T *>(b.matrix);
  auto *out = static_cast<T *>(outputs[0]);
  const double rows = static_cast<double>(b.rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (b.count * b.cols >= 65536)
#endif
  for (int64_t i = 0; i < b.count; ++i) {
    const auto *interval = b.intervals ? b.intervals + i : nullptr;
    const auto count =
        interval ? static_cast<int64_t>(interval->count) : b.cols;
    double x = interval ? interval->position : b.positions[i];
    if (!count || !std::isfinite(x)) {
      out[i] = 0;
      continue;
    }
    if (x < 0 || x >= rows) {
      x = std::fmod(x, rows);
      if (x < 0)
        x += rows;
      if (x >= rows)
        x = 0;
    }
    const auto l = static_cast<int64_t>(x);
    const auto *a = matrix + l * b.cols + (interval ? interval->first : 0);
    const auto *h = l + 1 == b.rows ? a - l * b.cols : a + b.cols;
    const auto *w =
        static_cast<const T *>(b.weights) +
        (interval ? static_cast<int64_t>(interval->offset) : i * b.cols);
    const T f = static_cast<T>(x - static_cast<double>(l));
    // Independent lanes let the compiler vectorize without fast-math.
    T lanes[4] = {};
    int64_t j = 0;
    for (; j <= count - 4; j += 4) {
      for (int k = 0; k < 4; ++k) {
        const auto col = j + k;
        lanes[k] += (a[col] + (h[col] - a[col]) * f) * w[col];
      }
    }
    T sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; j < count; ++j)
      sum += (a[j] + (h[j] - a[j]) * f) * w[j];
    out[i] = sum;
  }
  return C_SUCCESS;
}
} // namespace
REGISTER_CPU_KERNEL(periodic_row_dot, INSIGHT_DTYPE_F64, periodic_cpu<double>);
REGISTER_CPU_KERNEL(periodic_row_dot, INSIGHT_DTYPE_F32, periodic_cpu<float>);
