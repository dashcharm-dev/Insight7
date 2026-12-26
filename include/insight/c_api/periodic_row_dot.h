#pragma once
#include <stdint.h>

typedef struct InsightRowInterval {
  double position;
  uint64_t offset;
  uint32_t first, count;
} InsightRowInterval;

// Host descriptor. Pointers refer to contiguous buffers on the target device.
// Positions remain double precision even when the matrix uses float32.
typedef struct InsightPeriodicRows {
  const void *matrix;
  const double *positions;
  const InsightRowInterval *intervals;
  const void *weights;
  int64_t rows, cols, count;
} InsightPeriodicRows;

// Single-precision companion descriptor for devices without native FP64.
// Kernel selection uses the *_fpos operator names (see periodic_row_dot.h).
typedef struct InsightRowIntervalF32 {
  float position;
  uint64_t offset;
  uint32_t first, count;
} InsightRowIntervalF32;

typedef struct InsightPeriodicRowsF32 {
  const void *matrix;
  const float *positions;
  const InsightRowIntervalF32 *intervals;
  const void *weights;
  int64_t rows, cols, count;
} InsightPeriodicRowsF32;
