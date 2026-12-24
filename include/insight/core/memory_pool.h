// include/insight/core/memory_pool.h
#pragma once
#include "insight/core/place.h"
#include <cstddef>

namespace ins {

struct MemoryPoolStats {
  size_t allocation_count = 0;
  size_t reuse_count = 0;
  size_t cached_blocks = 0;
  size_t cached_bytes = 0;
  size_t peak_cached_bytes = 0;
};

size_t memory_pool_limit_bytes();
void set_memory_pool_limit_bytes(size_t limit_bytes);

MemoryPoolStats memory_pool_stats(DeviceKind kind, int device_id = 0);
void clear_memory_pool(DeviceKind kind, int device_id);
void clear_memory_pool();

namespace detail {

void *memory_pool_allocate(DeviceKind kind, int device_id, size_t size);
void memory_pool_deallocate(DeviceKind kind, int device_id, void *ptr,
                            size_t size);

} // namespace detail

} // namespace ins
