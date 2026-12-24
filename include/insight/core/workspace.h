#pragma once
#include "insight/core/array.h"
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ins {
/// Scratch storage for a sequence of synchronous operations on one device.
/// Start each batch with reset(), then take typed slices. Pointers expire at
/// reset or destruction. Finish all device work before either. A workspace
/// belongs to one caller at a time and never owns its input or output arrays.
class Workspace {
  Array storage_;
  size_t used_ = 0;

public:
  Workspace() = default;
  Workspace(const Workspace &) = delete;
  Workspace &operator=(const Workspace &) = delete;

  size_t capacity_bytes() const {
    return storage_.defined() ? storage_.nbytes() : 0;
  }
  size_t used_bytes() const { return used_; }

  void reset(const Place &place, size_t bytes) {
    INS_CHECK(bytes <= static_cast<size_t>(INT64_MAX), "Workspace: requested ",
              bytes, " bytes exceed the maximum array size");
    if (!storage_.defined() || storage_.place() != place ||
        bytes > capacity_bytes()) {
      storage_ =
          Array::empty(Shape({static_cast<int64_t>(bytes)}), DType::U8, place);
    }
    used_ = 0;
  }

  /// Allow up to alignof(T)-1 padding bytes between differently typed slices.
  template <class T> T *take(size_t count) {
    static_assert(std::is_trivial_v<T> && std::is_standard_layout_v<T>);
    if (count == 0)
      return nullptr;
    const auto remaining = capacity_bytes() - used_;
    INS_CHECK(remaining, "Workspace: no space left for ", count,
              " elements. Reserve more bytes with reset()");
    auto *start = storage_.data<uint8_t>() + used_;
    const size_t padding =
        (alignof(T) - reinterpret_cast<uintptr_t>(start) % alignof(T)) %
        alignof(T);
    INS_CHECK(padding <= remaining &&
                  count <= (remaining - padding) / sizeof(T),
              "Workspace: requested ", count, " elements of ", sizeof(T),
              " bytes with ", padding, " bytes of alignment padding, only ",
              remaining, " bytes remain. Reserve more bytes with reset()");
    used_ += padding + count * sizeof(T);
    return reinterpret_cast<T *>(start + padding);
  }
};
} // namespace ins
