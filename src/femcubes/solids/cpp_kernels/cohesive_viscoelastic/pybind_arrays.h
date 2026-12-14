#pragma once
// pybind_arrays.h
// NumPy array conventions of the reduced and principal-space bindings.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace cohesive_viscoelastic {
namespace bindings {

namespace py = pybind11;

/// Read-only input, converted to a C-contiguous float64 array if needed.
using InputArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
/// Array written in place: must already be C-contiguous float64 (bound with noconvert).
using OutputArray = py::array_t<double, py::array::c_style>;

inline void require_size(const py::array& array, py::ssize_t size, const char* name) {
    if (array.size() != size)
        throw std::invalid_argument(std::string(name) + " must hold " + std::to_string(size) + " values, got "
                                    + std::to_string(array.size()) + ".");
}

/// Number of points of an array with ``width`` values per point.
inline py::ssize_t points_of(const py::array& array, py::ssize_t width, const char* name) {
    if (array.size() % width != 0)
        throw std::invalid_argument(std::string(name) + " must hold " + std::to_string(width)
                                    + " values per point, got " + std::to_string(array.size()) + " values.");
    return array.size() / width;
}

/// Pointer and stride (0 for one value for all points, 1 for one value per point) of a property.
inline const double* property(const InputArray& array, py::ssize_t n, const char* name, std::ptrdiff_t& stride) {
    if (array.size() == 1) {
        stride = 0;
    } else if (array.size() == n) {
        stride = 1;
    } else {
        throw std::invalid_argument(std::string(name) + " must hold one value, or one value per point ("
                                    + std::to_string(n) + "), got " + std::to_string(array.size()) + ".");
    }
    return array.data();
}

} // namespace bindings
} // namespace cohesive_viscoelastic
