#undef NDEBUG  // keep asserts on even in optimized builds
#include <cassert>
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>

#include "matrix.h"

static bool near(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) < tol;
}

static bool near(const Matrix& A, const Matrix& B, double tol = 1e-9) {
    if (A.rows() != B.rows() || A.cols() != B.cols()) return false;
    for (std::size_t i = 0; i < A.rows(); i++)
        for (std::size_t j = 0; j < A.cols(); j++)
            if (!near(A(i, j), B(i, j), tol)) return false;
    return true;
}

static Matrix make(std::size_t r, std::size_t c, std::initializer_list<double> v) {
    Matrix M(r, c);
    auto it = v.begin();
    for (std::size_t i = 0; i < r; i++)
        for (std::size_t j = 0; j < c; j++) M(i, j) = *it++;
    return M;
}

template <typename F>
static bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

// Numerical gradient of scalar f at X: (f(X+h) - f(X-h)) / 2h per element.
// Compare your hand-written backward passes against this.
static Matrix numerical_grad(const std::function<double(const Matrix&)>& f,
                             Matrix X, double h = 1e-5) {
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

int main() {
    Matrix A = make(2, 3, {1, 2, 3, 4, 5, 6});
    Matrix B = make(3, 2, {7, 8, 9, 10, 11, 12});
    Matrix D = make(2, 3, {10, 20, 30, 40, 50, 60});

    // Construction and access
    assert(throws([] { Matrix(0, 3); }));
    assert(throws([&] { A(2, 0); }));
    assert(Matrix(2, 2, 1.5)(1, 1) == 1.5);

    // Element-wise ops
    assert(near(add(A, D), make(2, 3, {11, 22, 33, 44, 55, 66})));
    assert(near(subtract(D, A), make(2, 3, {9, 18, 27, 36, 45, 54})));
    assert(near(hadamard(A, D), make(2, 3, {10, 40, 90, 160, 250, 360})));
    assert(near(scale(A, 3), make(2, 3, {3, 6, 9, 12, 15, 18})));
    assert(throws([&] { add(A, B); }));

    // Transpose and multiply
    assert(near(transpose(A), make(3, 2, {1, 4, 2, 5, 3, 6})));
    assert(near(multiply(A, B), make(2, 2, {58, 64, 139, 154})));
    assert(throws([&] { multiply(A, A); }));

    // Dot
    Matrix v1 = make(3, 1, {1, 2, 3}), v2 = make(3, 1, {4, 5, 6});
    assert(near(dot(v1, v2), 32));
    assert(throws([&] { dot(A, B); }));

    // Softmax: sums to 1, known values, stable for huge inputs
    Matrix p = softmax(make(3, 1, {2, 1, 0}));
    assert(near(p(0, 0) + p(1, 0) + p(2, 0), 1.0));
    assert(near(p(0, 0), 0.6652409557748219));
    Matrix big = softmax(make(2, 1, {1000, 1000}));
    assert(near(big(0, 0), 0.5) && near(big(1, 0), 0.5));

    // ReLU
    assert(near(relu(make(2, 3, {-3, 2, -1, 4, -5, 6})),
                make(2, 3, {0, 2, 0, 4, 0, 6})));

    // Bias and linear
    Matrix bias = make(1, 3, {10, 20, 30});
    assert(near(add_bias(A, bias), make(2, 3, {11, 22, 33, 14, 25, 36})));
    assert(throws([&] { add_bias(A, make(1, 2, {1, 2})); }));
    Matrix lin = linear(make(2, 2, {1, 2, 3, 4}), make(2, 2, {2, 1, 1, 3}),
                        make(1, 2, {1, 2}));
    assert(near(lin, make(2, 2, {5, 9, 11, 17})));

    // Gradient checker self-test: d/dv1 of dot(v1, v2) is v2
    Matrix g = numerical_grad([&](const Matrix& x) { return dot(x, v2); }, v1);
    assert(near(g, v2, 1e-6));

    std::cout << "All tests passed.\n";
    return 0;
}
