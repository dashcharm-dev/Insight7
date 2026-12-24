// src/core/memory_pool.cpp
#include "insight/core/memory_pool.h"
#include "insight/core/exception.h"
#include <iterator>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace ins {
namespace {

constexpr size_t kDefaultMemoryPoolLimit = 256ULL * 1024 * 1024;

// Group nearby requests without padding tiny arrays or large model weights.
// Allocation and release must use the same physical size even across changes
// to the cache limit.
size_t block_size(size_t bytes) {
  if (bytes < 4096 || bytes > 16 * 1024 * 1024)
    return bytes;
  const size_t step = bytes <= 65536 ? 256 : bytes <= 1048576 ? 4096 : 65536;
  return (bytes + step - 1) / step * step;
}

struct DeviceKey {
  DeviceKind kind;
  int device_id;

  bool operator<(const DeviceKey &other) const {
    if (kind != other.kind)
      return kind < other.kind;
    return device_id < other.device_id;
  }
};

struct DevicePool {
  std::map<size_t, std::vector<void *>> free_blocks;
  size_t cached_blocks = 0;
  size_t cached_bytes = 0;
  size_t peak_cached_bytes = 0;
  size_t allocation_count = 0;
  size_t reuse_count = 0;
};

struct CachedBlock {
  DeviceKey key;
  void *ptr;
  size_t size;
};

std::mutex g_memory_pool_mutex;
std::map<DeviceKey, DevicePool> g_memory_pools;
size_t g_memory_pool_limit = kDefaultMemoryPoolLimit;

void set_backend_device(const C_DeviceInterface *iface, int device_id) {
  if (iface && iface->set_device) {
    C_Device_st dev;
    dev.id = device_id;
    iface->set_device(&dev);
  }
}

void release_backend_memory(const DeviceKey &key, void *ptr, size_t size) {
  if (!ptr)
    return;
  const C_DeviceInterface *iface = get_device_interface(key.kind);
  if (iface && iface->device_memory_deallocate) {
    set_backend_device(iface, key.device_id);
    C_Device_st dev;
    dev.id = key.device_id;
    iface->device_memory_deallocate(&dev, ptr, size);
  }
}

void release_blocks(std::vector<CachedBlock> &blocks) {
  for (const CachedBlock &block : blocks) {
    release_backend_memory(block.key, block.ptr, block.size);
  }
}

} // namespace

namespace detail {

void *memory_pool_allocate(DeviceKind kind, int device_id, size_t size) {
  if (size == 0)
    return nullptr;

  size = block_size(size);
  const DeviceKey key{kind, device_id};
  void *cached = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_memory_pool_mutex);
    auto pool_it = g_memory_pools.find(key);
    if (pool_it != g_memory_pools.end()) {
      auto block_it = pool_it->second.free_blocks.find(size);
      if (block_it != pool_it->second.free_blocks.end() &&
          !block_it->second.empty()) {
        cached = block_it->second.back();
        block_it->second.pop_back();
        if (block_it->second.empty())
          pool_it->second.free_blocks.erase(block_it);
        pool_it->second.cached_blocks--;
        pool_it->second.cached_bytes -= size;
        pool_it->second.reuse_count++;
      }
    }
  }

  const C_DeviceInterface *iface = get_device_interface(kind);
  if (cached) {
    set_backend_device(iface, device_id);
    return cached;
  }
  INS_CHECK(iface != nullptr, "Memory allocation requires the backend for ",
            get_device_type_name(kind), ":", device_id);
  INS_CHECK(iface->device_memory_allocate != nullptr,
            "Device memory_allocate not implemented");

  set_backend_device(iface, device_id);
  C_Device_st dev;
  dev.id = device_id;
  void *ptr = nullptr;
  C_Status status = iface->device_memory_allocate(&dev, &ptr, size);
  INS_CHECK(status == C_SUCCESS && ptr != nullptr,
            "Device allocation failed for ", size, " bytes on ",
            get_device_type_name(kind), ":", device_id);

  std::lock_guard<std::mutex> lock(g_memory_pool_mutex);
  g_memory_pools[key].allocation_count++;
  return ptr;
}

void memory_pool_deallocate(DeviceKind kind, int device_id, void *ptr,
                            size_t size) {
  if (!ptr)
    return;

  const DeviceKey key{kind, device_id};
  size = block_size(size);
  bool cached = false;
  {
    std::lock_guard<std::mutex> lock(g_memory_pool_mutex);
    if (size > 0 && g_memory_pool_limit > 0) {
      DevicePool &pool = g_memory_pools[key];
      if (size <= g_memory_pool_limit - pool.cached_bytes) {
        pool.free_blocks[size].push_back(ptr);
        pool.cached_blocks++;
        pool.cached_bytes += size;
        if (pool.cached_bytes > pool.peak_cached_bytes)
          pool.peak_cached_bytes = pool.cached_bytes;
        cached = true;
      }
    }
  }

  if (!cached)
    release_backend_memory(key, ptr, size);
}

} // namespace detail

size_t memory_pool_limit_bytes() {
  std::lock_guard<std::mutex> lock(g_memory_pool_mutex);
  return g_memory_pool_limit;
}

void set_memory_pool_limit_bytes(size_t limit_bytes) {
  std::vector<CachedBlock> blocks;
  {
    std::lock_guard<std::mutex> lock(g_memory_pool_mutex);
    for (auto &entry : g_memory_pools) {
      auto &pool = entry.second;
      while (pool.cached_bytes > limit_bytes) {
        auto last = std::prev(pool.free_blocks.end());
        blocks.push_back({entry.first, last->second.back(), last->first});
        pool.cached_bytes -= last->first;
        --pool.cached_blocks;
        last->second.pop_back();
        if (last->second.empty())
          pool.free_blocks.erase(last);
      }
    }
    g_memory_pool_limit = limit_bytes;
  }
  release_blocks(blocks);
}

MemoryPoolStats memory_pool_stats(DeviceKind kind, int device_id) {
  std::lock_guard<std::mutex> lock(g_memory_pool_mutex);
  auto it = g_memory_pools.find(DeviceKey{kind, device_id});
  if (it == g_memory_pools.end())
    return {};
  const DevicePool &pool = it->second;
  MemoryPoolStats stats;
  stats.allocation_count = pool.allocation_count;
  stats.reuse_count = pool.reuse_count;
  stats.cached_blocks = pool.cached_blocks;
  stats.cached_bytes = pool.cached_bytes;
  stats.peak_cached_bytes = pool.peak_cached_bytes;
  return stats;
}

void clear_memory_pool(DeviceKind kind, int device_id) {
  std::vector<CachedBlock> blocks;
  {
    std::lock_guard<std::mutex> lock(g_memory_pool_mutex);
    const DeviceKey key{kind, device_id};
    auto it = g_memory_pools.find(key);
    if (it == g_memory_pools.end())
      return;
    for (const auto &entry : it->second.free_blocks) {
      for (void *ptr : entry.second) {
        blocks.push_back({key, ptr, entry.first});
      }
    }
    g_memory_pools.erase(it);
  }
  release_blocks(blocks);
}

void clear_memory_pool() {
  std::vector<CachedBlock> blocks;
  {
    std::lock_guard<std::mutex> lock(g_memory_pool_mutex);
    for (const auto &pool_entry : g_memory_pools) {
      const DeviceKey &key = pool_entry.first;
      for (const auto &entry : pool_entry.second.free_blocks) {
        for (void *ptr : entry.second) {
          blocks.push_back({key, ptr, entry.first});
        }
      }
    }
    g_memory_pools.clear();
  }
  release_blocks(blocks);
}

} // namespace ins
