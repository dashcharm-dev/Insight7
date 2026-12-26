#include "insight/c_api/periodic_row_dot.h"
#include "../../registry/cpu_registry.h"

#include <cmath>
#include <type_traits>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define INS_ROW_AVX __attribute__((target("avx"), noinline))
#elif defined(_M_X64) && defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#define INS_ROW_AVX __declspec(noinline)
#endif

namespace {
#ifdef INS_ROW_AVX
bool has_avx() {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_cpu_supports("avx");
#else
  int regs[4];
  __cpuid(regs, 1);
  constexpr int mask = (1 << 27) | (1 << 28);
  return (regs[2] & mask) == mask && (_xgetbv(0) & 6) == 6;
#endif
}

// Preserve the four independent accumulators and scalar tail of the SSE2 path.
INS_ROW_AVX int64_t accumulate_avx(const double *a, const double *h,
                                   const double *w, double f, int64_t count,
                                   double *lanes) {
  const auto fraction = _mm256_set1_pd(f);
  auto acc = _mm256_setzero_pd();
  int64_t j = 0;
  if (f == 0) {
    for (; j <= count - 4; j += 4)
      acc = _mm256_add_pd(
          acc, _mm256_mul_pd(_mm256_loadu_pd(a + j), _mm256_loadu_pd(w + j)));
  } else {
    for (; j <= count - 4; j += 4) {
      const auto x = _mm256_loadu_pd(a + j);
      const auto delta = _mm256_sub_pd(_mm256_loadu_pd(h + j), x);
      const auto value = _mm256_add_pd(x, _mm256_mul_pd(delta, fraction));
      acc = _mm256_add_pd(acc, _mm256_mul_pd(value, _mm256_loadu_pd(w + j)));
    }
  }
  _mm256_storeu_pd(lanes, acc);
  return j;
}
#endif
template <class T> C_Status periodic_cpu(void **inputs, void **outputs) {
  const auto &b = *static_cast<const InsightPeriodicRows *>(inputs[0]);
  const auto *matrix = static_cast<const T *>(b.matrix);
  auto *out = static_cast<T *>(outputs[0]);
  const double rows = static_cast<double>(b.rows);
#ifdef INS_ROW_AVX
  static const bool use_avx = has_avx();
#endif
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
      if (x >= rows && x < 0x1p52) {
        // Integer periods multiply exactly here. If division rounds up,
        // the negative remainder correction below restores one period.
        const auto periods = static_cast<int64_t>(x / rows);
        x -= static_cast<double>(periods) * rows;
      } else {
        x = std::fmod(x, rows);
      }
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
    T lanes[4] = {};
    int64_t j = 0;
    if (x == static_cast<double>(l)) {
      // Keep the same four partial sums and scalar tail as interpolation.
#ifdef INS_ROW_AVX
      if constexpr (std::is_same_v<T, double>) {
        if (use_avx && count >= 32)
          j = accumulate_avx(a, h, w, f, count, lanes);
      }
#endif
      for (; j <= count - 4; j += 4) {
        for (int k = 0; k < 4; ++k)
          lanes[k] += a[j + k] * w[j + k];
      }
      T sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
      for (; j < count; ++j)
        sum += a[j] * w[j];
      out[i] = sum;
      continue;
    }
#if defined(__SSE2__) || defined(_M_X64)
    if constexpr (std::is_same_v<T, double>) {
#ifdef INS_ROW_AVX
      if (use_avx && count >= 32) {
        j = accumulate_avx(a, h, w, f, count, lanes);
      } else
#endif
      {
        const auto fraction = _mm_set1_pd(f);
        auto low = _mm_setzero_pd();
        auto high = _mm_setzero_pd();
        for (; j <= count - 4; j += 4) {
          const auto x0 = _mm_loadu_pd(a + j);
          const auto x1 = _mm_loadu_pd(a + j + 2);
          const auto d0 = _mm_sub_pd(_mm_loadu_pd(h + j), x0);
          const auto d1 = _mm_sub_pd(_mm_loadu_pd(h + j + 2), x1);
          const auto y0 = _mm_add_pd(x0, _mm_mul_pd(d0, fraction));
          const auto y1 = _mm_add_pd(x1, _mm_mul_pd(d1, fraction));
          low = _mm_add_pd(low, _mm_mul_pd(y0, _mm_loadu_pd(w + j)));
          high = _mm_add_pd(high, _mm_mul_pd(y1, _mm_loadu_pd(w + j + 2)));
        }
        _mm_storeu_pd(lanes, low);
        _mm_storeu_pd(lanes + 2, high);
      }
    } else {
      const auto fraction = _mm_set1_ps(f);
      auto acc = _mm_setzero_ps();
      for (; j <= count - 4; j += 4) {
        const auto x0 = _mm_loadu_ps(a + j);
        const auto delta = _mm_sub_ps(_mm_loadu_ps(h + j), x0);
        const auto value = _mm_add_ps(x0, _mm_mul_ps(delta, fraction));
        acc = _mm_add_ps(acc, _mm_mul_ps(value, _mm_loadu_ps(w + j)));
      }
      _mm_storeu_ps(lanes, acc);
    }
#else
    for (; j <= count - 4; j += 4) {
      for (int k = 0; k < 4; ++k) {
        const auto col = j + k;
        lanes[k] += (a[col] + (h[col] - a[col]) * f) * w[col];
      }
    }
#endif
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
