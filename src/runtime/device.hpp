#pragma once

#include <vector>
#include <cstddef>

enum class DeviceType
{
    CPU,
    GPU,
};


struct Device
{
    DeviceType type;
    std::size_t id;
};
