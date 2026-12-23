#pragma once
#include "insight/core/array.h"
#include <algorithm>
#include <type_traits>
#include <vector>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace ins {
/// Materialize a row-major host matrix as a transposed, contiguous Array.
/// Stage at most 8 MiB (or one output row) for a device upload.
template <class T>
Array transpose_upload(const std::vector<T> &source, int64_t rows, int64_t cols,
                       const Place &place) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  INS_CHECK(rows > 0 && cols > 0 &&
                source.size() / static_cast<size_t>(cols) ==
                    static_cast<size_t>(rows) &&
                source.size() % cols == 0,
            "transpose_upload: got ", source.size(), " values for ", rows, "x",
            cols, ", expected positive dimensions matching the input");
  if (!place.is_cpu())
    place.set_current();
  Array output = Array::empty(Shape({cols, rows}), dtype_of<T>(), place);
  T *dst = output.data<T>();
  const int64_t chunk =
      place.is_cpu()
          ? cols
          : std::min(cols, std::max<int64_t>(1, (8 * 1024 * 1024 / sizeof(T)) /
                                                    rows));
  Array staging;
  if (!place.is_cpu())
    staging = Array::empty(Shape({chunk, rows}), dtype_of<T>(), CPUPlace());
  constexpr int64_t tile = 32;
  for (int64_t start = 0; start < cols; start += chunk) {
    const auto length = std::min(chunk, cols - start);
    auto *block = place.is_cpu() ? dst : staging.data<T>();
    // Partition output rows so each worker writes disjoint contiguous tiles.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (length * rows >= 262144)
#endif
    for (int64_t i = 0; i < length; i += tile) {
      const auto end_i = std::min(length, i + tile);
      for (int64_t j = 0; j < rows; j += tile) {
        const auto end_j = std::min(rows, j + tile);
        // Transpose register-sized squares inside the cache tile. Neither
        // the input pitch nor the staged output pitch needs to be aligned.
        int64_t r = j;
#if defined(__SSE2__) || defined(_M_X64)
        constexpr int lanes = 16 / sizeof(T);
        for (; r + lanes <= end_j; r += lanes) {
          const T *src = source.data() + r * cols + start;
          int64_t c = i;
          for (; c + lanes <= end_i; c += lanes) {
            auto *out = block + c * rows + r;
            if constexpr (std::is_same_v<T, double>) {
              const auto row0 = _mm_loadu_pd(src + c);
              const auto row1 = _mm_loadu_pd(src + c + cols);
              _mm_storeu_pd(out, _mm_unpacklo_pd(row0, row1));
              _mm_storeu_pd(out + rows, _mm_unpackhi_pd(row0, row1));
            } else {
              auto row0 = _mm_loadu_ps(src + c);
              auto row1 = _mm_loadu_ps(src + c + cols);
              auto row2 = _mm_loadu_ps(src + c + 2 * cols);
              auto row3 = _mm_loadu_ps(src + c + 3 * cols);
              _MM_TRANSPOSE4_PS(row0, row1, row2, row3);
              _mm_storeu_ps(out, row0);
              _mm_storeu_ps(out + rows, row1);
              _mm_storeu_ps(out + 2 * rows, row2);
              _mm_storeu_ps(out + 3 * rows, row3);
            }
          }
          for (; c < end_i; ++c)
            for (int k = 0; k < lanes; ++k)
              block[c * rows + r + k] = src[c + k * cols];
        }
#endif
        for (; r < end_j; ++r) {
          const auto *src = source.data() + r * cols + start;
          for (int64_t c = i; c < end_i; ++c)
            block[c * rows + r] = src[c];
        }
      }
    }
    if (!place.is_cpu())
      place.copy_from_host(dst + start * rows, block,
                           length * rows * sizeof(T));
  }
  return output;
}
} // namespace ins
