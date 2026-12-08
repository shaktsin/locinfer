#pragma once

#include <vector>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include "dtype.hpp"


struct TensorSpec
{
    DType dtype;
    std::vector<std::size_t> shape;

    std::size_t numel() const
    {
        for (const auto dim : shape) {
            if (dim == 0) return 0;
        }
        std::size_t total = 1;
        for (const auto dim : shape)
        {
            if (total > std::numeric_limits<std::size_t>::max() / dim) {
                throw std::overflow_error("Tensor element count overflow");
            }
            total *= dim;
        }
        return total;
    }


    std::size_t size_bytes() const
    {
        std::size_t dtype_size = 0;
        switch (dtype)
        {
            case DType::FP16:
                dtype_size = 2; // FP16 is 2 bytes
                break;
            case DType::FP32:
                dtype_size = 4;
                break;
            default:
                throw std::runtime_error("Unsupported data type");
        }
        const auto count = numel();
        if (count > std::numeric_limits<std::size_t>::max() / dtype_size) {
            throw std::overflow_error("Tensor byte size overflow");
        }
        return count * dtype_size;
    }

};
