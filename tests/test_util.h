#ifndef TEST_UTIL_H
#define TEST_UTIL_H

// Shared helpers for test files. A header (not .cpp) so make test
// doesn't try to build it as its own test program.

#undef NDEBUG  // keep asserts on even in optimized builds
#include <cassert>
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>

#include "matrix.h"

// Matrices hold float (about 7 significant digits), so compare relative to
// the size of the numbers: tol 1e-5 means "agree to about 5 digits".
inline bool near(double a, double b, double tol = 1e-5) {
    return std::abs(a - b) <= tol * std::max({1.0, std::abs(a), std::abs(b)});
}

inline bool near(const Matrix& A, const Matrix& B, double tol = 1e-5) {
    if (A.rows() != B.rows() || A.cols() != B.cols()) return false;
    for (std::size_t i = 0; i < A.rows(); i++)
        for (std::size_t j = 0; j < A.cols(); j++)
            if (!near(A(i, j), B(i, j), tol)) return false;
    return true;
}

template <typename F>
bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

// Numerical gradient of scalar f at X: (f(X+h) - f(X-h)) / 2h per element.
// h is large because a float can't represent tiny steps accurately: with
// h = 1e-5 the difference up - down would be mostly rounding error.
inline Matrix numerical_grad(const std::function<double(const Matrix&)>& f,
                             Matrix X, double h = 1e-2) {
    Matrix G(X.rows(), X.cols());
    for (std::size_t i = 0; i < X.rows(); i++)
        for (std::size_t j = 0; j < X.cols(); j++) {
            double orig = X(i, j);
            X(i, j) = orig + h; double up = f(X);
            X(i, j) = orig - h; double down = f(X);
            X(i, j) = orig;
            G(i, j) = (up - down) / (2 * h);
        }
    return G;
}

// Sum of A * R element-wise. Using this as the "loss" makes R the upstream
// gradient dL/dA, so a backward pass called with dy = R can be checked
// against numerical_grad of this.
inline double weighted_sum(const Matrix& A, const Matrix& R) {
    double s = 0.0;
    for (std::size_t i = 0; i < A.rows(); i++)
        for (std::size_t j = 0; j < A.cols(); j++) s += A(i, j) * R(i, j);
    return s;
}

#endif
