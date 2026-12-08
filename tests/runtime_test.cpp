#include "runtime/tensor.hpp"
#include "backends/cpu/cpu_buffer.hpp"

#include <limits>
#include <memory>
#include <stdexcept>

void require(bool condition) {
    if (!condition) {
        throw std::runtime_error("Runtime test failed");
    }
}

template <typename F>
void require_overflow(F&& function) {
    bool rejected = false;
    try {
        function();
    } catch (const std::overflow_error&) {
        rejected = true;
    }
    require(rejected);
}

int main() {
    auto buffer = std::make_shared<CpuBuffer<float>>(6);
    Tensor tensor({DType::FP32, {2, 3}}, buffer);
    require(tensor.numel() == 6);
    require(tensor.spec().size_bytes() == 24);
    require(tensor.device().type == DeviceType::CPU);
    require(tensor.is_contiguous());
    buffer->data()[0] = 1.5f;
    require(static_cast<float*>(tensor.data_ptr())[0] == 1.5f);
    const Tensor& const_tensor = tensor;
    require(static_cast<const float*>(const_tensor.data_ptr())[0] == 1.5f);

    bool rejected = false;
    try {
        Tensor invalid({DType::FP32, {1}}, nullptr);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected);

    rejected = false;
    try {
        Tensor too_large({DType::FP32, {7}}, buffer);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected);

    const auto max = std::numeric_limits<std::size_t>::max();
    require_overflow([&] { (void)TensorSpec{DType::FP16, {max, 2}}.numel(); });
    require_overflow([&] { (void)TensorSpec{DType::FP16, {max}}.size_bytes(); });
    require(TensorSpec{DType::FP32, {0, max}}.size_bytes() == 0);
    require(TensorSpec{DType::FP32, {}}.numel() == 1);
}
