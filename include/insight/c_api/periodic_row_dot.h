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
