#pragma once
#include "insight/c_api/kernel.h"
#include "insight/c_api/periodic_row_dot.h"
#include "insight/core/profiler.h"
#include "insight/core/workspace.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <optional>
#include <type_traits>
#include <vector>

namespace ins {
/// Contiguous intervals of nonzero weights, with optional reuse of the
/// previous interval. Omitted columns make no contribution to the dot product.
template <class T> class RowDotBatch {
  template <class> friend class PeriodicRowDot;
  std::vector<InsightRowInterval> rows_;
  std::vector<T> weights_;
  size_t width_;
  size_t max_width_ = 0;

public:
  explicit RowDotBatch(size_t width) : width_(width) {
    INS_CHECK(width > 0 && width <= UINT32_MAX, "RowDotBatch: width ", width,
              " outside [1, 4294967295]");
  }
  size_t size() const { return rows_.size(); }
  size_t width() const { return width_; }
  size_t weight_count() const { return weights_.size(); }
  const std::vector<InsightRowInterval> &intervals() const { return rows_; }
  const std::vector<T> &weights() const { return weights_; }
  void clear() {
    max_width_ = 0;
    rows_.clear();
    weights_.clear();
  }
  void reserve(size_t rows, size_t values) {
    rows_.reserve(rows);
    weights_.reserve(values);
  }
  void append(double position, size_t first, const T *values, size_t count) {
    INS_CHECK(first <= width_ && count <= width_ - first,
              "RowDotBatch: interval starting at ", first, " with ", count,
              " columns exceeds width ", width_);
    INS_CHECK(values || !count, "RowDotBatch: missing weights for ", count,
              " columns");
    // Compare object representations to preserve signed zeros and NaN payloads.
    // Only the weight span is shared. Each row keeps its own column and phase.
    if (count && !rows_.empty() && rows_.back().count == count &&
        std::memcmp(weights_.data() + rows_.back().offset, values,
                    count * sizeof(T)) == 0) {
      rows_.push_back({position, rows_.back().offset,
                       static_cast<uint32_t>(first),
                       static_cast<uint32_t>(count)});
      return;
    }
    const auto offset = weights_.size();
    if (count)
      weights_.insert(weights_.end(), values, values + count);
    rows_.push_back({position, offset, static_cast<uint32_t>(first),
                     static_cast<uint32_t>(count)});
    max_width_ = (std::max)(max_width_, count);
  }
  void repeat(double position) {
    INS_CHECK(!rows_.empty(),
              "RowDotBatch: append a row before repeating its weights");
    auto row = rows_.back();
    row.position = position;
    rows_.push_back(row);
  }
  void extend(const RowDotBatch &other) {
    INS_CHECK(this != &other, "RowDotBatch: cannot append a batch to itself");
    INS_CHECK(width_ == other.width_, "RowDotBatch: got width ", other.width_,
              ", expected ", width_);
    const auto offset = weights_.size();
    weights_.insert(weights_.end(), other.weights_.begin(),
                    other.weights_.end());
    max_width_ = (std::max)(max_width_, other.max_width_);
    for (auto row : other.rows_) {
      row.offset += offset;
      rows_.push_back(row);
    }
  }
};

/// One successful call. Device kernel time overlaps dispatch_and_wait_ms.
struct RowDotProfile {
  size_t samples = 0;
  size_t max_width = 0;
  size_t active_weights = 0;
  size_t stored_weights = 0;
  size_t upload_bytes = 0;
  size_t download_bytes = 0;
  double upload_ms = 0;
  double dispatch_and_wait_ms = 0;
  double download_ms = 0;
  double device_kernel_ms = 0;
};

/// Synchronous host batch against a resident, contiguous [rows, cols] matrix.
/// Wrap positions modulo rows, interpolate adjacent rows, then dot each
/// interpolated row with its own weights. Nonfinite positions produce zero.
/// Exact integer positions read only the selected row, even if the adjacent
/// row contains nonfinite values.
/// Reuse one workspace per concurrent caller. GPU capacity grows on demand.
template <class T> class PeriodicRowDot {
  static_assert(std::is_same_v<T, double> || std::is_same_v<T, float>);
  Workspace scratch_;
  std::vector<T> converted_weights_;

public:
  PeriodicRowDot() = default;
  PeriodicRowDot(const PeriodicRowDot &) = delete;
  PeriodicRowDot &operator=(const PeriodicRowDot &) = delete;

  std::vector<T> operator()(const Array &matrix,
                            const std::vector<double> &positions,
                            const std::vector<T> &weights,
                            RowDotProfile *profile = nullptr) {
    return run<T>(matrix, positions.data(), positions.size(), weights, nullptr,
                  profile);
  }
  std::vector<T> operator()(const Array &matrix, const RowDotBatch<T> &batch,
                            RowDotProfile *profile = nullptr) {
    return run(matrix, nullptr, batch.size(), batch.weights_, &batch, profile);
  }

  /// Convert stored weights once, borrowing the original interval layout.
  /// Repeated rows keep their shared offsets and double-precision positions.
  template <class U>
  std::vector<T> sample_cast(const Array &matrix, const RowDotBatch<U> &batch,
                             RowDotProfile *profile = nullptr) {
    static_assert(std::is_same_v<U, float> || std::is_same_v<U, double>);
    if constexpr (std::is_same_v<U, T>)
      return (*this)(matrix, batch, profile);
    converted_weights_.resize(batch.weights_.size());
    std::transform(batch.weights_.begin(), batch.weights_.end(),
                   converted_weights_.begin(),
                   [](U value) { return static_cast<T>(value); });
    return run(matrix, nullptr, batch.size(), converted_weights_, &batch,
               profile);
  }

private:
  template <class U>
  std::vector<T> run(const Array &matrix, const double *positions, size_t n,
                     const std::vector<T> &weights,
                     const RowDotBatch<U> *packed, RowDotProfile *profile) {
    constexpr auto type = dtype_of<T>();
    INS_CHECK(matrix.defined(), "periodic_row_dot: provide a defined matrix");
    INS_CHECK(matrix.dtype() == type, "periodic_row_dot: got matrix dtype ",
              dtype_name(matrix.dtype()), ", expected ", dtype_name(type));
    INS_CHECK(matrix.shape().ndim() == 2,
              "periodic_row_dot: expected a contiguous 2D matrix, got ",
              matrix.shape().ndim(), " dimensions");
    INS_CHECK(matrix.is_contiguous(),
              "periodic_row_dot: use matrix.contiguous() before sampling a "
              "strided view");
    const auto rows = matrix.shape().dim(0), cols = matrix.shape().dim(1);
    INS_CHECK(rows > 0 && cols > 0,
              "periodic_row_dot: expected positive dimensions, got ", rows, "x",
              cols);
    if (packed) {
      const auto width = packed->width();
      INS_CHECK(width == static_cast<size_t>(cols),
                "periodic_row_dot: batch width ", width, ", expected ", cols);
    } else {
      INS_CHECK(weights.size() / cols == n && weights.size() % cols == 0,
                "periodic_row_dot: got ", weights.size(), " weights, expected ",
                n, " rows of ", cols);
    }
    // Empty intervals contribute zero without touching the resident matrix.
    if (weights.empty()) {
      if (profile) {
        *profile = {};
        profile->samples = n;
      }
      return std::vector<T>(n);
    }
    const auto place = matrix.place();
    const auto *intervals = packed ? packed->rows_.data() : nullptr;
    const auto max_width =
        packed ? packed->max_width_ : static_cast<size_t>(cols);
    const auto lookup = [&](const char *name, const ins::Place &target) {
      return insight_find_kernel(name, static_cast<int32_t>(target.kind()),
                                 static_cast<int32_t>(type));
    };
    // Packed intervals may be much shorter than the matrix row. A single
    // warp can handle each short interval without a block-wide barrier.
    // Devices without FP64 (for example Iluvatar CoreX) can expose a variant
    // whose descriptor carries single-precision positions, so the kernel does
    // not perform any double arithmetic. Only float matrices can use it.
    InsightKernel kernel = nullptr;
    constexpr size_t narrow_limit = 512;
    if constexpr (std::is_same_v<T, float>) {
      if (!place.is_cpu() && max_width <= narrow_limit)
        kernel = lookup("periodic_row_dot_narrow_fpos", place);
      if (!kernel && !place.is_cpu())
        kernel = lookup("periodic_row_dot_fpos", place);
    }
    const bool use_fpos = kernel != nullptr;
    bool run_on_cpu = place.is_cpu();
    if (!kernel && !place.is_cpu() && max_width <= narrow_limit)
      kernel = lookup("periodic_row_dot_narrow", place);
    if (!kernel)
      kernel = lookup("periodic_row_dot", place);
    if (!kernel && !run_on_cpu) {
      kernel = lookup("periodic_row_dot", ins::CPUPlace(0));
      run_on_cpu = true;
    }
    INS_CHECK(kernel, "periodic_row_dot: no ", dtype_name(type), " kernel on ",
              place.to_string(), ", load the CPU or CUDA backend");
    std::vector<T> result(n);
    InsightPeriodicRows batch{matrix.data(),          positions, intervals,
                              weights.data(),         rows,      cols,
                              static_cast<int64_t>(n)};
    InsightPeriodicRowsF32 fpos_batch{matrix.data(),          nullptr, nullptr,
                                      weights.data(),         rows,    cols,
                                      static_cast<int64_t>(n)};
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    Clock::time_point upload_start, dispatch_start, download_start;
    std::optional<Timer> timer;
    T *output = result.data();
    if (!run_on_cpu) {
      place.set_current();
      const size_t row_bytes =
          use_fpos ? (intervals ? sizeof(InsightRowIntervalF32) : sizeof(float))
                   : (intervals ? sizeof(InsightRowInterval) : sizeof(double));
      const size_t weight_bytes = weights.size() * sizeof(T);
      const size_t limit = static_cast<size_t>(INT64_MAX);
      INS_CHECK(weight_bytes <= limit &&
                    n <= (limit - weight_bytes) / (row_bytes + sizeof(T)),
                "periodic_row_dot: split batch of ", n,
                " rows into smaller batches");
      scratch_.reset(place, weight_bytes + n * (row_bytes + sizeof(T)));
      if (profile) {
        timer.emplace(place);
        upload_start = Clock::now();
      }
      if (use_fpos) {
        if (intervals) {
          std::vector<InsightRowIntervalF32> host_rows(n);
          for (size_t i = 0; i < n; ++i) {
            host_rows[i] = {static_cast<float>(intervals[i].position),
                            intervals[i].offset, intervals[i].first,
                            intervals[i].count};
          }
          auto *device_rows = scratch_.take<InsightRowIntervalF32>(n);
          place.copy_from_host(device_rows, host_rows.data(), n * row_bytes);
          fpos_batch.intervals = device_rows;
        } else {
          std::vector<float> host_positions(n);
          for (size_t i = 0; i < n; ++i)
            host_positions[i] = static_cast<float>(positions[i]);
          auto *device_positions = scratch_.take<float>(n);
          place.copy_from_host(device_positions, host_positions.data(),
                               n * row_bytes);
          fpos_batch.positions = device_positions;
        }
      } else if (intervals) {
        auto *device_rows = scratch_.take<InsightRowInterval>(n);
        place.copy_from_host(device_rows, intervals, n * row_bytes);
        batch.intervals = device_rows;
      } else {
        auto *device_positions = scratch_.take<double>(n);
        place.copy_from_host(device_positions, positions, n * row_bytes);
        batch.positions = device_positions;
      }
      auto *device_weights = scratch_.take<T>(weights.size());
      place.copy_from_host(device_weights, weights.data(), weight_bytes);
      batch.weights = device_weights;
      fpos_batch.weights = device_weights;
      output = scratch_.take<T>(n);
      // This kernel takes a host descriptor, so dispatch directly without Array
      // metadata conversion or a fallback that would misinterpret device
      // pointers.
      void *inputs[] = {use_fpos ? static_cast<void *>(&fpos_batch)
                                 : static_cast<void *>(&batch),
                        nullptr};
      void *outputs[] = {output, nullptr};
      if (profile) {
        dispatch_start = Clock::now();
        if (timer)
          timer->start();
      }
      const auto status = kernel(inputs, outputs);
      if (status == C_FALLBACK && !place.is_cpu()) {
        run_on_cpu = true;
      } else {
        INS_CHECK(status == C_SUCCESS, "periodic_row_dot failed on ",
                  place.to_string(), ": ", place.get_last_error());
      }
      if (profile) {
        if (timer)
          timer->stop();
        download_start = Clock::now();
      }
      if (!run_on_cpu)
        place.copy_to_host(result.data(), output, n * sizeof(T));
    }
    if (run_on_cpu) {
      // Some GPU backends (for example Iluvatar CoreX without FP64) cannot
      // execute this dtype. Run the operator on the CPU backend instead.
      Array host_matrix = matrix;
      if (!place.is_cpu()) {
        host_matrix = matrix.to(ins::CPUPlace(0));
        kernel = lookup("periodic_row_dot", ins::CPUPlace(0));
        INS_CHECK(kernel,
                  "periodic_row_dot: CPU fallback kernel not found for ",
                  dtype_name(type));
      }
      InsightPeriodicRows cpu_batch{
          host_matrix.data(),     positions, intervals,
          weights.data(),         rows,      cols,
          static_cast<int64_t>(n)};
      void *cpu_inputs[] = {&cpu_batch, nullptr};
      void *cpu_outputs[] = {result.data(), nullptr};
      const auto cpu_status = kernel(cpu_inputs, cpu_outputs);
      INS_CHECK(cpu_status == C_SUCCESS,
                "periodic_row_dot CPU fallback failed: ",
                ins::CPUPlace(0).get_last_error());
      if (profile) {
        dispatch_start = download_start = Clock::now();
      }
    }
    if (profile) {
      const auto finish = Clock::now();
      RowDotProfile stats;
      stats.samples = n;
      stats.max_width = max_width;
      stats.stored_weights = weights.size();
      stats.dispatch_and_wait_ms =
          Milliseconds(download_start - dispatch_start).count();
      if (timer) {
        stats.upload_ms = Milliseconds(dispatch_start - upload_start).count();
        stats.device_kernel_ms = timer->elapsed_ms();
        stats.download_ms = Milliseconds(finish - download_start).count();
        stats.upload_bytes =
            n * (intervals ? sizeof(*intervals) : sizeof(*positions)) +
            weights.size() * sizeof(T);
        stats.download_bytes = n * sizeof(T);
      }
      if (intervals) {
        for (size_t i = 0; i < n; ++i) {
          stats.active_weights += intervals[i].count;
        }
      } else {
        stats.active_weights = weights.size();
      }
      *profile = stats;
    }
    return result;
  }
};
} // namespace ins
