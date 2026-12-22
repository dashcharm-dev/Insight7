#include "insight/insight.h"
#include <gtest/gtest.h>
#include <iostream>
#include <string>
#include <string_view>

namespace {
class CPUEnvironment : public testing::Environment {
public:
  explicit CPUEnvironment(const std::string &backend) : backend_(backend) {}

  void SetUp() override {
    if (!backend_.empty()) {
      ins::init(ins::InitOptions{std::nullopt, backend_});
      ASSERT_EQ(ins::active_gpu_backend_name(), backend_);
      ASSERT_GT(ins::device_count(ins::DeviceKind::GPU), 0u);
    } else {
      ins::init({"cpu"});
    }
    ins::set_device(ins::CPUPlace());
    ASSERT_EQ(ins::has_device(ins::DeviceKind::GPU), !backend_.empty());
  }

private:
  std::string backend_;
};
} // namespace

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  const bool with_gpu = argc > 1 && std::string_view(argv[1]) == "--with-gpu";
  if (with_gpu && argc != 3) {
    std::cerr << "--with-gpu requires a backend name, e.g. --with-gpu cuda\n";
    return 2;
  }
  testing::AddGlobalTestEnvironment(
      new CPUEnvironment(with_gpu ? argv[2] : ""));
  return RUN_ALL_TESTS();
}
