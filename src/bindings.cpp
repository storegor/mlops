#include "CholeskyDecomposition.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_cholesky, m) {
    m.doc() = "Cholesky decomposition module";

    py::class_<CholeskyDecomposition>(m, "CholeskyDecomposition")
        .def_static("decompose", &CholeskyDecomposition::decompose,
                    "Compute Cholesky decomposition of a symmetric positive-definite matrix",
                    py::arg("matrix"))
        .def_static("solve", &CholeskyDecomposition::solve,
                    "Solve linear system Ax=b using Cholesky decomposition",
                    py::arg("L"), py::arg("b"))
        .def_static("determinant", &CholeskyDecomposition::determinant,
                    "Compute determinant using Cholesky factor",
                    py::arg("L"));
}

