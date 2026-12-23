# Periodic row sampling on CPU and CUDA

Use `ins::PeriodicRowDot<T>` for repeated batches against a contiguous matrix.
The matrix lives on the target device. Positions and weights are host vectors.
The call returns a host vector and completes the transfer before returning.
Use `double` or `float` for the matrix and weights. Positions always use
`double` to preserve the interpolation fraction for large row indices.

For each position, the operator wraps by the row count, linearly interpolates
between adjacent rows (including the last and first), then takes a dot product
with that sample's weights. A nonfinite position produces zero. Parallel
reduction can change the last few bits compared with serial accumulation.

```cpp
#include "insight/init.h"
#include "insight/ops/creation.h"
#include "insight/ops/periodic_row_dot.h"

ins::init();
auto place = ins::CPUPlace(); // or ins::GPUPlace(0)
auto matrix = ins::to_array(std::vector<double>{1, 2, 3, 4, 5, 6},
                            ins::Shape({2, 3}), ins::DType::F64, place);
ins::PeriodicRowDot<double> sample;
auto dense = sample(matrix, {0, 1}, {0, 2, 3, 0, 2, 3}); // {13, 28}

ins::RowDotBatch<double> batch(3);
const double weights[] = {2, 3};
batch.append(0, 1, weights, 2); // position, first column, weights, count
batch.repeat(1);               // new position, same weights
auto packed = sample(matrix, batch); // {13, 28}
batch.clear(); // retain vector capacity for the next batch
```

Within a batch, `append` shares storage with the previous row when the
weight spans have identical lengths and bytes, even at different first
columns. Signed zeros remain distinct. Use `repeat` to skip the comparison
when both the column range and weights are known to be unchanged.

Omitted columns make no contribution. An empty interval gives zero.
`append` copies its weights, and `repeat` adds only a row descriptor.
`extend` combines batches of equal width. Use one sampler per concurrent
caller. Reusing the sampler retains its largest device buffer. Each CUDA call
uploads the positions or descriptors and the stored weights, launches one
kernel and copies the results back. CPU calls read host inputs directly.

## Reduction strategy

On x86 with SSE2, the CPU kernel processes four columns at a time with
unaligned loads. It keeps the same four accumulators and scalar tail as the
portable implementation. On x86-64 the double-precision kernel checks for AVX
support at runtime, including operating system support for YMM registers.
For intervals of at least 32 columns it uses one 256-bit vector per group
of four doubles when available. Shorter intervals use SSE2.

CUDA uses one warp per sample when every active interval has at most 512
columns. For dense inputs the active width is the matrix width. For packed
inputs the batch tracks its longest interval as it grows, so a short span in a wide
matrix still takes the warp path. If any interval exceeds the limit, the
entire batch uses one 128-thread block per sample. Backends without the narrow
kernel use the original kernel. The threshold was measured on a Quadro P620
and may need tuning on other devices.

## Profiling a batch

Pass a caller-owned profile to measure one successful call. Both dense and
packed inputs accept the optional last argument.

```cpp
ins::RowDotProfile profile;
auto samples = sample(matrix, batch, &profile);
```

The record is replaced on each call, including empty batches. `active_weights`
counts repeated intervals once per sample, while `stored_weights` counts the
values actually stored. `max_width` is the largest interval in the batch.

Host timings cover input copies, kernel dispatch through completion, and
output copies. They exclude validation, workspace allocation and profile
collection. GPU profiling inserts a synchronizing device timer around the
kernel. Its `device_kernel_ms` overlaps `dispatch_and_wait_ms` and should not
be added to the host times. CPU calls report zero transfer bytes, transfer
times and device time. Omit the profile to avoid timer events and extra
synchronization during throughput measurements.

## Transposed uploads

`ins::transpose_upload(source, rows, cols, place)` in
`insight/ops/transpose_upload.h` materializes a contiguous
`[cols, rows]` array from a row-major host vector. On CPU the tiles go directly
to the destination. Device uploads use a host buffer of up to 8 MiB or one
output row, whichever is larger.

## Reusing scratch storage

`ins::Workspace` in `insight/core/workspace.h` manages one allocation.
Call `reset(place, bytes)` at the beginning of each batch and
`take<T>(count)` for each typed slice. Include alignment padding in the byte
budget. A larger request or a change of device can replace the allocation.
Complete all work using the returned pointers before reset or destruction.
The workspace does not synchronize streams.

The global memory pool groups requests from 4 KiB to 16 MiB into size
classes. Cache statistics and limits count physical bytes, including
rounding. Lowering the limit immediately releases cached blocks, starting
with the largest blocks on each device.
