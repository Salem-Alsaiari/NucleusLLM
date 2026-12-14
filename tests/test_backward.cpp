#include "test_util.h"

#include <iostream>
#include <random>
#include <vector>

#include "backward.h"

int main() {
    std::mt19937 rng(123);
    const double tol = 1e-6;

    // ---- Cross-entropy ----
    // Uniform logits: loss is log(vocab_size)
    Matrix flat(2, 4);
    assert(near(cross_entropy(flat, {0, 3}), std::log(4.0)));
    // Confident and right: loss ~0. Confident and wrong: loss ~ the gap.
    assert(near(cross_entropy(Matrix{{50, 0, 0}}, {0}), 0.0, 1e-12));
    assert(near(cross_entropy(Matrix{{50, 0, 0}}, {1}), 50.0, 1e-9));
    // Huge logits don't overflow
    assert(std::isfinite(cross_entropy(Matrix{{1e6, -1e6}}, {1})));
    // Bad targets are rejected
    assert(throws([] { cross_entropy(Matrix{{1, 2}}, {2}); }));
    assert(throws([] { cross_entropy(Matrix{{1, 2}}, {0, 1}); }));

    // Gradient matches numerical
    Matrix logits = Matrix::random(3, 5, rng, 2.0);
    std::vector<std::size_t> targets = {4, 0, 2};
    Matrix dlogits = cross_entropy_backward(logits, targets);
    assert(near(dlogits, numerical_grad(
        [&](const Matrix& L) { return cross_entropy(L, targets); }, logits), tol));

    // ---- multiply ----
    Matrix A = Matrix::random(3, 4, rng, 1.0);
    Matrix B = Matrix::random(4, 2, rng, 1.0);
    Matrix R = Matrix::random(3, 2, rng, 1.0);  // upstream gradient
    MultiplyGrads mg = multiply_backward(A, B, R);
    assert(near(mg.dA, numerical_grad(
        [&](const Matrix& X) { return weighted_sum(multiply(X, B), R); }, A), tol));
    assert(near(mg.dB, numerical_grad(
        [&](const Matrix& X) { return weighted_sum(multiply(A, X), R); }, B), tol));
    assert(throws([&] { multiply_backward(A, B, Matrix(2, 2)); }));

    // ---- linear ----
    Matrix bias = Matrix::random(1, 2, rng, 1.0);
    LinearGrads lg = linear_backward(A, B, R);
    assert(near(lg.dinput, numerical_grad(
        [&](const Matrix& X) { return weighted_sum(linear(X, B, bias), R); }, A), tol));
    assert(near(lg.dweights, numerical_grad(
        [&](const Matrix& X) { return weighted_sum(linear(A, X, bias), R); }, B), tol));
    assert(near(lg.dbias, numerical_grad(
        [&](const Matrix& X) { return weighted_sum(linear(A, B, X), R); }, bias), tol));
    assert(near(sum_rows(Matrix{{1, 2}, {3, 4}}), Matrix{{4, 6}}));

    // ---- gelu ----
    Matrix gx = Matrix::random(3, 4, rng, 2.0);
    Matrix gR = Matrix::random(3, 4, rng, 1.0);
    assert(near(gelu_backward(gx, gR), numerical_grad(
        [&](const Matrix& X) { return weighted_sum(gelu(X), gR); }, gx), tol));
    assert(throws([&] { gelu_backward(gx, R); }));

    // ---- layer norm ----
    Matrix lx = Matrix::random(3, 4, rng, 2.0);
    Matrix gamma = Matrix::random(1, 4, rng, 1.0);
    Matrix beta = Matrix::random(1, 4, rng, 1.0);
    LayerNormGrads ln = layer_norm_backward(lx, gamma, gR);
    assert(near(ln.dx, numerical_grad(
        [&](const Matrix& X) { return weighted_sum(layer_norm(X, gamma, beta), gR); }, lx), tol));
    assert(near(ln.dgamma, numerical_grad(
        [&](const Matrix& X) { return weighted_sum(layer_norm(lx, X, beta), gR); }, gamma), tol));
    assert(near(ln.dbeta, numerical_grad(
        [&](const Matrix& X) { return weighted_sum(layer_norm(lx, gamma, X), gR); }, beta), tol));
    assert(throws([&] { layer_norm_backward(lx, Matrix(1, 3), gR); }));

    // ---- embed ----
    Matrix table = Matrix::random(5, 3, rng, 1.0);
    std::vector<std::size_t> ids = {2, 0, 2, 4};  // id 2 repeats
    Matrix eR = Matrix::random(4, 3, rng, 1.0);
    assert(near(embed_backward(eR, ids, 5), numerical_grad(
        [&](const Matrix& X) { return weighted_sum(embed(X, ids), eR); }, table), tol));
    assert(throws([&] { embed_backward(eR, {0, 1}, 5); }));
    assert(throws([&] { embed_backward(eR, {0, 1, 2, 5}, 5); }));

    // ---- Chain: loss through linear -> gelu -> linear (a feed-forward) ----
    Matrix x = Matrix::random(4, 3, rng, 1.0);
    Matrix W1 = Matrix::random(3, 6, rng, 0.5), b1 = Matrix::random(1, 6, rng, 0.5);
    Matrix W2 = Matrix::random(6, 5, rng, 0.5), b2 = Matrix::random(1, 5, rng, 0.5);
    std::vector<std::size_t> t = {1, 4, 0, 3};
    auto loss_of_W1 = [&](const Matrix& W) {
        return cross_entropy(linear(gelu(linear(x, W, b1)), W2, b2), t);
    };
    Matrix h = linear(x, W1, b1);
    Matrix g = gelu(h);
    Matrix dout = cross_entropy_backward(linear(g, W2, b2), t);
    Matrix dg = linear_backward(g, W2, dout).dinput;
    Matrix dh = gelu_backward(h, dg);
    Matrix dW1 = linear_backward(x, W1, dh).dweights;
    assert(near(dW1, numerical_grad(loss_of_W1, W1), tol));

    std::cout << "All backward tests passed.\n";
    return 0;
}
