#pragma once

#include "device.hpp"
#include <cstddef>

class Storage
{
public:
    virtual ~Storage() = default;

    virtual Device device() const = 0;
    virtual std::size_t size_bytes() const = 0;
    virtual void* data_ptr() noexcept = 0;
    virtual const void* data_ptr() const noexcept = 0;
};
