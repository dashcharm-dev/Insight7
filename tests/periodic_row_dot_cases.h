#pragma once
#include "insight/ops/creation.h"
#include "insight/ops/periodic_row_dot.h"
#include "insight/ops/transpose_upload.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace ins {
inline void check_periodic_row_dot(const Place &place) {
  Workspace scratch;
  EXPECT_ANY_THROW(scratch.take<float>(1));
  scratch.reset(place, 64);
  auto *base = scratch.take<uint8_t>(3);
  auto *aligned = scratch.take<double>(3);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(aligned) % alignof(double), 0u);
  EXPECT_EQ(scratch.used_bytes(), 32u);
  EXPECT_ANY_THROW(scratch.take<double>(5));
  EXPECT_ANY_THROW(scratch.take<double>(SIZE_MAX));
  scratch.reset(place, 32);
  EXPECT_EQ(scratch.take<uint8_t>(1), base);
  EXPECT_EQ(scratch.capacity_bytes(), 64u);
  EXPECT_EQ(scratch.take<float>(0), nullptr);
  PeriodicRowDot<double> op;
  auto m = to_array(std::vector<double>{1, 2, 3, 4, 5, 6}, Shape({2, 3}),
                    DType::F64, place);
  EXPECT_TRUE(op(m, {}, {}).empty());
  EXPECT_ANY_THROW(op(m, {0}, {1, 2}));
  EXPECT_EQ(op(m, {0}, {1, 1, 1}), std::vector<double>{6});
  auto result = op(m,
                   {-.25, 2.5, 1, std::numeric_limits<double>::quiet_NaN(),
                    std::numeric_limits<double>::infinity(), -1e-30},
                   std::vector<double>(18, 1));
  EXPECT_EQ(result, (std::vector<double>{8.25, 10.5, 15, 0, 0, 6}));
  EXPECT_EQ(op(m, {0.5}, {1, 0, 0}), std::vector<double>{2.5});
  auto cycle =
      to_array(std::vector<double>{1, 2, 4}, Shape({3, 1}), DType::F64, place);
  EXPECT_EQ(op(cycle, {3, 8.5, 0x1p52 - 0.5, 0x1p52, 0x1p52 + 1},
               std::vector<double>(5, 1)),
            (std::vector<double>{1, 2.5, 1.5, 2, 4}));
  // Integer samples do not interpolate with a nonfinite neighbor.
  for (int64_t width : {3, 35, 513}) {
    std::vector<double> data(2 * width,
                             std::numeric_limits<double>::quiet_NaN());
    std::fill_n(data.begin() + width, width, 2.0);
    auto matrix = to_array(data, Shape({2, width}), DType::F64, place);
    std::vector<double> weights(width, 0.5);
    RowDotBatch<double> exact(width);
    exact.append(-1, 0, weights.data(), width);
    exact.repeat(3);
    exact.repeat(0.5);
    auto values = op(matrix, exact);
    ASSERT_EQ(values.size(), 3u);
    EXPECT_EQ(values[0], width);
    EXPECT_EQ(values[1], width);
    EXPECT_TRUE(std::isnan(values[2]));
  }
  RowDotBatch<double> packed(3);
  EXPECT_ANY_THROW(packed.repeat(0));
  const double w[] = {2, 3};
  EXPECT_ANY_THROW(packed.append(0, 2, w, 2));
  packed.append(0, 1, w, 2);
  packed.repeat(1);
  RowDotBatch<double> more(3);
  more.append(0.5, 0, w, 1);
  more.append(0, 3, nullptr, 0);
  packed.extend(more);
  EXPECT_EQ(packed.weight_count(), 3u);
  EXPECT_EQ(op(m, packed), (std::vector<double>{13, 28, 5, 0}));
  RowDotProfile profile;
  EXPECT_EQ(op(m, packed, &profile), (std::vector<double>{13, 28, 5, 0}));
  EXPECT_EQ(profile.samples, 4u);
  EXPECT_EQ(profile.max_width, 2u);
  EXPECT_EQ(profile.active_weights, 5u);
  EXPECT_EQ(profile.stored_weights, 3u);
  EXPECT_EQ(profile.upload_bytes,
            place.is_cpu()
                ? 0u
                : 4 * sizeof(InsightRowInterval) + 3 * sizeof(double));
  EXPECT_EQ(profile.download_bytes, place.is_cpu() ? 0u : 4 * sizeof(double));
  EXPECT_EQ(op(m, {0}, {1, 1, 1}, &profile), std::vector<double>{6});
  EXPECT_EQ(profile.max_width, 3u);
  EXPECT_EQ(profile.active_weights, 3u);
  packed.clear();
  EXPECT_TRUE(op(m, packed, &profile).empty());
  EXPECT_EQ(profile.samples, 0u);
  EXPECT_EQ(profile.upload_bytes, 0u);
  packed.append(0, 0, nullptr, 0);
  packed.repeat(1);
  EXPECT_EQ(op(m, packed, &profile), (std::vector<double>{0, 0}));
  EXPECT_EQ(profile.samples, 2u);
  EXPECT_EQ(profile.max_width, 0u);
  EXPECT_EQ(profile.upload_bytes, 0u);
  EXPECT_EQ(profile.download_bytes, 0u);
  EXPECT_ANY_THROW(op(m, RowDotBatch<double>(4)));
  RowDotBatch<double> shared(3);
  double changing[] = {2, 3};
  shared.append(0, 1, changing, 2);
  shared.append(1, 0, w, 2);
  shared.repeat(0);
  changing[1] = 4;
  shared.append(1, 0, changing, 2);
  EXPECT_EQ(shared.weight_count(), 4u);
  EXPECT_EQ(op(m, shared, &profile), (std::vector<double>{13, 23, 8, 28}));
  EXPECT_EQ(profile.active_weights, 8u);
  EXPECT_EQ(profile.stored_weights, 4u);
  EXPECT_EQ(profile.upload_bytes,
            place.is_cpu()
                ? 0u
                : 4 * sizeof(InsightRowInterval) + 4 * sizeof(double));
  auto float_matrix = to_array(std::vector<float>{1, 2, 3, 4, 5, 6},
                               Shape({2, 3}), DType::F32, place);
  PeriodicRowDot<float> cast_op;
  EXPECT_EQ(cast_op.sample_cast(float_matrix, shared, &profile),
            (std::vector<float>{13, 23, 8, 28}));
  EXPECT_EQ(profile.active_weights, 8u);
  EXPECT_EQ(profile.stored_weights, 4u);
  EXPECT_ANY_THROW(cast_op.sample_cast(float_matrix, RowDotBatch<double>(4)));
  shared.clear();
  shared.append(0.5, 2, w, 1);
  shared.append(0, 0, nullptr, 0);
  EXPECT_EQ(cast_op.sample_cast(float_matrix, shared),
            (std::vector<float>{9, 0}));
  shared.clear();
  const double zero[] = {0.0, -0.0};
  shared.append(0, 0, zero, 1);
  shared.append(0, 0, zero + 1, 1);
  EXPECT_EQ(shared.weight_count(), 2u);
  // Partial warp groups, unaligned intervals, and a change of reduction
  // strategy on the same sampler and matrix.
  auto wide = to_array(std::vector<double>(2 * 515, 1.0), Shape({2, 515}),
                       DType::F64, place);
  std::vector<double> ones(513, 1);
  RowDotBatch<double> batch(515);
  for (size_t count : {512, 513, 31}) {
    batch.clear();
    RowDotBatch<double> source(515);
    source.append(0.5, 1, ones.data(), count);
    batch.extend(source);
    batch.repeat(-0.25);
    batch.repeat(std::numeric_limits<double>::infinity());
    batch.append(1, 0, nullptr, 0);
    batch.append(0, 2, ones.data(), 7);
    const double sum = static_cast<double>(count);
    EXPECT_EQ(op(wide, batch, &profile),
              (std::vector<double>{sum, sum, 0, 0, 7}));
    EXPECT_EQ(profile.max_width, count);
  }
  // Cross the SIMD dispatch boundary with unaligned spans and all tail sizes.
  std::vector<double> data64(82), weights64(35);
  for (size_t j = 0; j < data64.size(); ++j)
    data64[j] = static_cast<double>(j % 17) - 8;
  for (size_t j = 0; j < weights64.size(); ++j)
    weights64[j] = static_cast<double>(j % 9) - 4;
  auto mat64 = to_array(data64, Shape({2, 41}), DType::F64, place);
  RowDotBatch<double> boundaries(41);
  std::vector<double> expected64;
  for (size_t count = 31; count <= 35; ++count) {
    boundaries.append(-0.25, 1, weights64.data(), count);
    double sum = 0;
    for (size_t j = 0; j < count; ++j)
      sum += (0.25 * data64[42 + j] + 0.75 * data64[1 + j]) * weights64[j];
    expected64.push_back(sum);
  }
  EXPECT_EQ(op(mat64, boundaries), expected64);
  PeriodicRowDot<float> single;
  EXPECT_ANY_THROW(single(m, {0}, {1, 2, 3}));
  for (int64_t width : {1, 31, 128, 129, 1000, 1003}) {
    std::vector<float> data(width * 2), weights(width * 3);
    for (size_t i = 0; i < data.size(); ++i)
      data[i] = static_cast<float>(i % 13) * 0.01f;
    for (size_t i = 0; i < weights.size(); ++i)
      weights[i] = static_cast<float>(i % 7) * 0.125f;
    auto mat = to_array(data, Shape({2, width}), DType::F32, place);
    auto values = single(mat, {0, 0.5, 1}, weights);
    for (int i = 0; i < 3; ++i) {
      double expected = 0;
      for (int64_t j = 0; j < width; ++j)
        expected += ((1 - i * 0.5) * data[j] + i * 0.5 * data[width + j]) *
                    weights[i * width + j];
      EXPECT_NEAR(values[i], expected, 1e-4);
    }
  }
}

inline void check_transpose_upload(const Place &place) {
  EXPECT_ANY_THROW(transpose_upload(std::vector<double>{1}, 2, 1, place));
  // Exercise partial register tiles on each axis with unaligned strides.
  for (int64_t height : {1, 3, 4, 5, 33, 35}) {
    constexpr int64_t width = 39;
    std::vector<float> input(height * width);
    for (size_t i = 0; i < input.size(); ++i)
      input[i] = static_cast<float>(i);
    const auto result =
        transpose_upload(input, height, width, place).to(CPUPlace());
    ASSERT_EQ(result.shape(), Shape({width, height}));
    const auto *values = result.data<float>();
    for (int64_t r = 0; r < height; ++r)
      for (int64_t c = 0; c < width; ++c)
        ASSERT_EQ(values[c * height + r], input[r * width + c]);
  }
  // Cross tile boundaries and the 8 MiB staging boundary.
  constexpr int64_t rows = 65, cols = 16133;
  std::vector<double> src(rows * cols);
  for (size_t i = 0; i < src.size(); ++i)
    src[i] = static_cast<double>(i);
  auto out = transpose_upload(src, rows, cols, place).to(CPUPlace());
  ASSERT_EQ(out.shape().dim(0), cols);
  ASSERT_EQ(out.shape().dim(1), rows);
  const auto *data = out.data<double>();
  for (int64_t i = 0; i < rows; ++i)
    for (int64_t j = 0; j < cols; ++j)
      if (data[j * rows + i] != src[i * cols + j])
        FAIL() << "mismatch at (" << i << ", " << j << ")";
}
} // namespace ins
