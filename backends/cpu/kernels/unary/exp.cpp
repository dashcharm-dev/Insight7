// backends/cpu/kernels/unary/exp.cpp
#include "common.h"
#include <cmath>
#include <complex>

#ifdef __cplusplus
extern "C" {
#endif

C_Status exp_kernel_cpu(void **inputs, void **outputs) {
  InsightArray *x = (InsightArray *)inputs[0];
  InsightArray *out = (InsightArray *)outputs[0];

  if (!x || !out) {
    cpu_set_last_error("exp: null array pointer");
    return C_FAILED;
  }

  if (x->numel != out->numel) {
    cpu_set_last_error("exp: shape mismatch");
    return C_FAILED;
  }

  switch (x->dtype) {
  case INSIGHT_DTYPE_F32:
    UNARY_KERNEL_LOOP(float, [](float v) { return std::exp(v); });
    break;
  case INSIGHT_DTYPE_F64:
    UNARY_KERNEL_LOOP(double, [](double v) { return std::exp(v); });
    break;
  case INSIGHT_DTYPE_C32:
    UNARY_KERNEL_LOOP(std::complex<float>,
                      [](std::complex<float> v) { return std::exp(v); });
    break;
  case INSIGHT_DTYPE_C64:
    UNARY_KERNEL_LOOP(std::complex<double>,
                      [](std::complex<double> v) { return std::exp(v); });
    break;
  case INSIGHT_DTYPE_F16:
    UNARY_HALF_LOOP(uint16_t, insight::f16_to_f32, insight::f32_to_f16,
                    [](float v) { return std::exp(v); });
    break;
  case INSIGHT_DTYPE_BF16:
    UNARY_HALF_LOOP(uint16_t, insight::bf16_to_f32, insight::f32_to_bf16,
                    [](float v) { return std::exp(v); });
    break;

  default:
    cpu_set_last_error("exp: expected a floating-point or complex input");
    return C_FAILED;
  }

  return C_SUCCESS;
}

#ifdef __cplusplus
}
#endif

REGISTER_CPU_KERNEL(exp, INSIGHT_DTYPE_F32, exp_kernel_cpu);
REGISTER_CPU_KERNEL(exp, INSIGHT_DTYPE_F64, exp_kernel_cpu);
REGISTER_CPU_KERNEL(exp, INSIGHT_DTYPE_F16, exp_kernel_cpu);
REGISTER_CPU_KERNEL(exp, INSIGHT_DTYPE_BF16, exp_kernel_cpu);
REGISTER_CPU_KERNEL(exp, INSIGHT_DTYPE_C32, exp_kernel_cpu);
REGISTER_CPU_KERNEL(exp, INSIGHT_DTYPE_C64, exp_kernel_cpu);
