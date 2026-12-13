#undef NDEBUG  // keep asserts on even in optimized builds
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

#include "model.h"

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

template <typename F>
static bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

int main() {
    // causal_mask + softmax_rows: lower-triangular weights, rows sum to 1
    Matrix w = softmax_rows(causal_mask(Matrix{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}));
    assert(near(w(0, 0), 1.0) && w(0, 1) == 0.0 && w(0, 2) == 0.0);
    assert(w(1, 2) == 0.0);
    for (std::size_t i = 0; i < 3; i++)
        assert(near(w(i, 0) + w(i, 1) + w(i, 2), 1.0));
    assert(throws([] { causal_mask(Matrix{{1, 2}}); }));

    // Hand-checked example: X = I, all weights = I, so Q = K = V = I.
    // Row 0 sees only itself. Row 1 scores are (0, 1/sqrt2).
    Matrix I = Matrix{{1, 0}, {0, 1}};
    Matrix out = attention(I, I, I, I);
    double e = std::exp(1.0 / std::sqrt(2.0));
    assert(near(out, Matrix{{1, 0}, {1 / (1 + e), e / (1 + e)}}));

    // Shapes: 4 tokens, d_model 3, d_head 2, d_value 5
    std::mt19937 rng(42);
    Matrix X = Matrix::random(4, 3, rng, 1.0);
    Matrix Wq = Matrix::random(3, 2, rng, 1.0);
    Matrix Wk = Matrix::random(3, 2, rng, 1.0);
    Matrix Wv = Matrix::random(3, 5, rng, 1.0);
    Matrix y = attention(X, Wq, Wk, Wv);
    assert(y.rows() == 4 && y.cols() == 5);

    // First token only attends to itself, so its output is its own value row
    Matrix V = multiply(X, Wv);
    for (std::size_t j = 0; j < 5; j++) assert(near(y(0, j), V(0, j)));

    // Causality: changing the last token must not change earlier outputs
    Matrix X2 = X;
    for (std::size_t j = 0; j < 3; j++) X2(3, j) += 10.0;
    Matrix y2 = attention(X2, Wq, Wk, Wv);
    for (std::size_t i = 0; i < 3; i++)
        for (std::size_t j = 0; j < 5; j++) assert(y2(i, j) == y(i, j));
    assert(!near(y2(3, 0), y(3, 0)));

    // Mismatched Q/K widths are rejected
    assert(throws([&] { attention(X, Wq, Matrix::random(3, 4, rng), Wv); }));

    std::cout << "All model tests passed.\n";
    return 0;
}
