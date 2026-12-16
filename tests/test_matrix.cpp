#undef NDEBUG  // keep asserts on even in optimized builds
#include <cassert>
#include <cmath>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

#include "matrix.h"
#include "test_util.h"


int main() {
    Matrix A = Matrix{{1, 2, 3}, {4, 5, 6}};
    Matrix B = Matrix{{7, 8}, {9, 10}, {11, 12}};
    Matrix D = Matrix{{10, 20, 30}, {40, 50, 60}};

    // Construction and access
    assert(throws([] { Matrix(0, 3); }));
    assert(throws([&] { A(2, 0); }));
    assert(Matrix(2, 2, 1.5)(1, 1) == 1.5);

    // Element-wise ops
    assert(near(add(A, D), Matrix{{11, 22, 33}, {44, 55, 66}}));
    assert(near(subtract(D, A), Matrix{{9, 18, 27}, {36, 45, 54}}));
    assert(near(hadamard(A, D), Matrix{{10, 40, 90}, {160, 250, 360}}));
    assert(near(scale(A, 3), Matrix{{3, 6, 9}, {12, 15, 18}}));
    assert(throws([&] { add(A, B); }));

    // Transpose and multiply
    assert(near(transpose(A), Matrix{{1, 4}, {2, 5}, {3, 6}}));
    assert(near(multiply(A, B), Matrix{{58, 64}, {139, 154}}));
    assert(throws([&] { multiply(A, A); }));

    // Dot
    Matrix v1 = Matrix{{1}, {2}, {3}}, v2 = Matrix{{4}, {5}, {6}};
    assert(near(dot(v1, v2), 32));
    assert(throws([&] { dot(A, B); }));

    // Softmax: sums to 1, known values, stable for huge inputs
    Matrix p = softmax(Matrix{{2}, {1}, {0}});
    assert(near(p(0, 0) + p(1, 0) + p(2, 0), 1.0));
    assert(near(p(0, 0), 0.6652409557748219));
    Matrix big = softmax(Matrix{{1000}, {1000}});
    assert(near(big(0, 0), 0.5) && near(big(1, 0), 0.5));

    // Row-wise softmax: each row matches column softmax of that row
    Matrix rows = softmax_rows(Matrix{{2, 1, 0}, {1000, 1000, 1000}, {-5, 0, 5}});
    assert(near(transpose(Matrix{{rows(0, 0), rows(0, 1), rows(0, 2)}}),
                softmax(Matrix{{2}, {1}, {0}})));
    for (std::size_t i = 0; i < 3; i++)
        assert(near(rows(i, 0) + rows(i, 1) + rows(i, 2), 1.0));
    assert(near(rows(1, 0), 1.0 / 3));
    assert(near(rows(2, 0), std::exp(-10.0) / (std::exp(-10.0) + std::exp(-5.0) + 1)));
    // A huge negative entry (like an attention mask) gets ~0 probability
    Matrix masked = softmax_rows(Matrix{{1, -1e9}});
    assert(near(masked(0, 0), 1.0) && near(masked(0, 1), 0.0));

    // ReLU
    assert(near(relu(Matrix{{-3, 2, -1}, {4, -5, 6}}),
                Matrix{{0, 2, 0}, {4, 0, 6}}));

    // GELU: known values, ~x for large x, ~0 for very negative x
    Matrix ge = gelu(Matrix{{0, 1, -1, 10, -10}});
    assert(near(ge(0, 0), 0.0));
    assert(near(ge(0, 1), 0.8411919906082768));
    assert(near(ge(0, 2), -0.15880800939172324));
    assert(near(ge(0, 3), 10.0) && near(ge(0, 4), 0.0));

    // Layer norm: each row ends with mean 0, variance ~1
    Matrix ones = Matrix{{1, 1, 1}}, zeros = Matrix{{0, 0, 0}};
    Matrix ln = layer_norm(Matrix{{1, 2, 3}, {10, 20, 60}}, ones, zeros);
    for (std::size_t i = 0; i < 2; i++) {
        double m = (ln(i, 0) + ln(i, 1) + ln(i, 2)) / 3;
        double v = (ln(i, 0) * ln(i, 0) + ln(i, 1) * ln(i, 1) + ln(i, 2) * ln(i, 2)) / 3 - m * m;
        assert(near(m, 0.0) && near(v, 1.0, 1e-4));
    }
    double s = 1.0 / std::sqrt(2.0 / 3 + 1e-5);
    assert(near(ln, Matrix{{-s, 0, s}, {ln(1, 0), ln(1, 1), ln(1, 2)}}));
    // gamma scales, beta shifts
    Matrix ln2 = layer_norm(Matrix{{1, 2, 3}}, Matrix{{2, 2, 2}}, Matrix{{5, 5, 5}});
    assert(near(ln2, Matrix{{5 - 2 * s, 5, 5 + 2 * s}}));
    // A constant row gives beta, not NaN
    assert(near(layer_norm(Matrix{{4, 4, 4}}, ones, Matrix{{1, 2, 3}}), Matrix{{1, 2, 3}}));
    assert(throws([&] { layer_norm(A, Matrix{{1, 1}}, Matrix{{0, 0}}); }));

    // Bias and linear
    Matrix bias = Matrix{{10, 20, 30}};
    assert(near(add_bias(A, bias), Matrix{{11, 22, 33}, {14, 25, 36}}));
    assert(throws([&] { add_bias(A, Matrix{{1, 2}}); }));
    Matrix lin = linear(Matrix{{1, 2}, {3, 4}}, Matrix{{2, 1}, {1, 3}},
                        Matrix{{1, 2}});
    assert(near(lin, Matrix{{5, 9}, {11, 17}}));

    // Embedding lookup picks rows in order, repeats allowed
    Matrix table = Matrix{{0, 1}, {10, 11}, {20, 21}};
    assert(near(embed(table, {2, 0, 2}), Matrix{{20, 21}, {0, 1}, {20, 21}}));
    assert(throws([&] { embed(table, {3}); }));
    assert(throws([&] { embed(table, {}); }));
    // Position embeddings are just added
    assert(near(embed(table, {1, 1}) + Matrix{{1, 2}, {3, 4}},
                Matrix{{11, 13}, {13, 15}}));

    // Row slicing
    Matrix tall = Matrix{{1, 2}, {3, 4}, {5, 6}};
    assert(near(slice_rows(tall, 1, 2), Matrix{{3, 4}, {5, 6}}));
    assert(near(slice_rows(tall, 0, 1), Matrix{{1, 2}}));
    assert(throws([&] { slice_rows(tall, 2, 2); }));
    assert(throws([&] { slice_rows(tall, 0, 0); }));
    assert(throws([&] { slice_rows(tall, 4, 1); }));

    // Column slicing and joining
    Matrix wide = Matrix{{1, 2, 3, 4}, {5, 6, 7, 8}};
    assert(near(slice_cols(wide, 1, 2), Matrix{{2, 3}, {6, 7}}));
    assert(near(slice_cols(wide, 3, 1), Matrix{{4}, {8}}));
    assert(throws([&] { slice_cols(wide, 3, 2); }));
    assert(throws([&] { slice_cols(wide, 0, 0); }));
    assert(throws([&] { slice_cols(wide, 5, 1); }));
    assert(near(concat_cols({slice_cols(wide, 0, 1), slice_cols(wide, 1, 3)}), wide));
    assert(throws([&] { concat_cols({wide, Matrix{{1}}}); }));
    assert(throws([&] { concat_cols({}); }));

    // Gradient checker self-test: d/dv1 of dot(v1, v2) is v2
    Matrix g = numerical_grad([&](const Matrix& x) { return dot(x, v2); }, v1);
    assert(near(g, v2, 1e-2));

    // List constructor rejects ragged rows and empty lists
    assert(throws([] { Matrix{{1, 2}, {3}}; }));
    assert(throws([] { Matrix m = {}; (void)m; }));

    // Operators
    assert(near(A + D, add(A, D)));
    assert(near(D - A, subtract(D, A)));
    Matrix acc = A;
    acc += D;
    acc -= D;
    assert(near(acc, A));
    assert(throws([&] { A + B; }));
    assert(throws([&] { Matrix x = A; x += B; }));

    // Shape shows up in error messages
    try { multiply(A, A); assert(false); }
    catch (const std::invalid_argument& e) {
        assert(std::string(e.what()).find("2x3 and 2x3") != std::string::npos);
    }

    // multiply_at / multiply_bt match multiply with an explicit transpose.
    // Inner sizes 3, 8 and 13 cover "less than", "exactly" and "past" the
    // 8-wide chunks multiply_bt works in.
    std::mt19937 trng(7);
    for (std::size_t inner : {3, 8, 13}) {
        Matrix P = Matrix::random(inner, 5, trng, 1.0);  // inner x 5
        Matrix Q = Matrix::random(inner, 4, trng, 1.0);  // inner x 4
        Matrix at = multiply_at(P, Q);
        Matrix at_ref = multiply(transpose(P), Q);
        assert(at.rows() == 5 && at.cols() == 4);
        for (std::size_t i = 0; i < 5; i++)
            for (std::size_t j = 0; j < 4; j++) assert(at(i, j) == at_ref(i, j));  // exact

        Matrix R = Matrix::random(6, inner, trng, 1.0);  // 6 x inner
        Matrix S = Matrix::random(3, inner, trng, 1.0);  // 3 x inner
        Matrix bt = multiply_bt(R, S);
        assert(bt.rows() == 6 && bt.cols() == 3);
        assert(near(bt, multiply(R, transpose(S))));
    }
    // Sizes around the kernel's 4 x 16 tiles: exact tiles, one short, one
    // past, and leftover rows and columns together. Checked against a plain
    // triple loop that doesn't share any code with the kernel.
    auto reference = [](const Matrix& X, const Matrix& Y) {
        Matrix Z(X.rows(), Y.cols());
        for (std::size_t i = 0; i < X.rows(); i++)
            for (std::size_t j = 0; j < Y.cols(); j++) {
                double sum = 0.0;
                for (std::size_t k = 0; k < X.cols(); k++) sum += X(i, k) * Y(k, j);
                Z(i, j) = static_cast<Scalar>(sum);
            }
        return Z;
    };
    struct Size { std::size_t n, inner, m; };
    for (Size sz : {Size{4, 1, 16}, Size{3, 5, 15}, Size{5, 7, 17}, Size{8, 13, 32},
                    Size{9, 20, 37}, Size{1, 1, 1}, Size{12, 64, 48},
                    Size{203, 100, 130}}) {  // big enough to run on threads
        Matrix X = Matrix::random(sz.n, sz.inner, trng, 1.0);
        Matrix Y = Matrix::random(sz.inner, sz.m, trng, 1.0);
        Matrix ref = reference(X, Y);
        assert(near(multiply(X, Y), ref));
        assert(near(multiply_at(transpose(X), Y), ref));
        assert(near(multiply_bt(X, transpose(Y)), ref));
    }

    assert(throws([&] { multiply_at(Matrix(2, 3), Matrix(3, 2)); }));
    assert(throws([&] { multiply_bt(Matrix(2, 3), Matrix(3, 2)); }));

    // Random: same seed gives same weights, values are not all equal
    std::mt19937 rng1(42), rng2(42);
    Matrix w1 = Matrix::random(4, 5, rng1), w2 = Matrix::random(4, 5, rng2);
    assert(near(w1, w2));
    assert(!near(w1(0, 0), w1(0, 1)));
    Matrix w3 = Matrix::random(4, 5, rng1);  // rng moved on, so different
    assert(!near(w1, w3));

    // ---- slice_block / paste_block ----
    {
        Matrix M = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
        Matrix b = slice_block(M, 1, 2, 1, 2);
        assert(near(b, Matrix{{5, 6}, {8, 9}}));
        Matrix Z(3, 3);
        paste_block(Z, b, 0, 1);
        assert(near(Z, Matrix{{0, 5, 6}, {0, 8, 9}, {0, 0, 0}}));
        assert(throws([&] { slice_block(M, 2, 2, 0, 1); }));
        assert(throws([&] { paste_block(Z, b, 2, 0); }));
    }

    std::cout << "All matrix tests passed.\n";
    return 0;
}
