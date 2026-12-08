#pragma once

#include "runtime/storage.hpp"

#include <cstddef>
#include <span>
#include <vector>

template <typename T>
class CpuBuffer final : public Storage
{
public:
    explicit CpuBuffer(std::size_t count) : storage_(count) {}

    std::size_t size() const noexcept { return storage_.size(); }
    std::span<T> data() noexcept { return storage_; }
    std::span<const T> data() const noexcept { return storage_; }

    Device device() const override { return {DeviceType::CPU, 0}; }
    std::size_t size_bytes() const override { return storage_.size() * sizeof(T); }
    void* data_ptr() noexcept override { return storage_.data(); }
    const void* data_ptr() const noexcept override { return storage_.data(); }

private:
    std::vector<T> storage_;
};
