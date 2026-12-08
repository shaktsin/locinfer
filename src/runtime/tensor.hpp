#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include "tensor_spec.hpp"
#include "storage.hpp"



class Tensor
{
public:


    Tensor(const TensorSpec& spec, std::shared_ptr<Storage> storage)
        : spec_(spec), storage_(std::move(storage))
    {
        if (!storage_) {
            throw std::invalid_argument("Tensor storage cannot be null");
        }
        if (storage_->size_bytes() < spec_.size_bytes())
        {
            throw std::runtime_error("Storage size is smaller than tensor size.");
        }
    }

    const TensorSpec& spec() const noexcept { return spec_; }
    Device device() const { return storage_->device(); }
    std::size_t numel() const { return spec_.numel(); }
    bool is_contiguous() const noexcept { return true; } // Assuming all tensors are contiguous for now
    void* data_ptr() noexcept { return storage_->data_ptr(); }
    const void* data_ptr() const noexcept { return static_cast<const Storage&>(*storage_).data_ptr(); }

private:
    TensorSpec spec_;
    std::shared_ptr<Storage> storage_;

};
