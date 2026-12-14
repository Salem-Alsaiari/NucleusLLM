#include "backward.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

static std::string shape(const Matrix& M) {
    return std::to_string(M.rows()) + "x" + std::to_string(M.cols());
}

static void check_targets(const Matrix& logits,
                          const std::vector<std::size_t>& targets,
                          const char* op) {
    if (targets.size() != logits.rows()) {
        throw std::invalid_argument(
            std::string(op) + ": need one target per row, got " +
            std::to_string(targets.size()) + " targets for " +
            shape(logits) + " logits."
        );
    }
    for (std::size_t t : targets) {
        if (t >= logits.cols()) {
            throw std::out_of_range(
                std::string(op) + ": target " + std::to_string(t) +
                " is outside the vocabulary (size " +
                std::to_string(logits.cols()) + ")."
            );
        }
    }
}

static void require_same_shape(const Matrix& A, const Matrix& B, const char* op) {
    if (A.rows() != B.rows() || A.cols() != B.cols()) {
        throw std::invalid_argument(
            std::string(op) + ": shapes must match, got " +
            shape(A) + " and " + shape(B) + "."
        );
    }
}

double cross_entropy(const Matrix& logits, const std::vector<std::size_t>& targets) {
    check_targets(logits, targets, "cross_entropy");

    double total = 0.0;

    for (std::size_t i = 0; i < logits.rows(); i++) {
        // -log softmax = log(sum exp) - logit, computed with the max
        // subtracted so exp() can't overflow.
        double max_value = logits(i, 0);
        for (std::size_t j = 1; j < logits.cols(); j++) {
            max_value = std::max(max_value, logits(i, j));
        }

        double sum = 0.0;
        for (std::size_t j = 0; j < logits.cols(); j++) {
            sum += std::exp(logits(i, j) - max_value);
        }

        total += std::log(sum) + max_value - logits(i, targets[i]);
    }

    return total / static_cast<double>(logits.rows());
}

Matrix cross_entropy_backward(const Matrix& logits,
                              const std::vector<std::size_t>& targets) {
    check_targets(logits, targets, "cross_entropy_backward");

    Matrix grad = softmax_rows(logits);
    const double n = static_cast<double>(logits.rows());

    for (std::size_t i = 0; i < grad.rows(); i++) {
        grad(i, targets[i]) -= 1.0;
        for (std::size_t j = 0; j < grad.cols(); j++) {
            grad(i, j) /= n;
        }
    }

    return grad;
}

MultiplyGrads multiply_backward(const Matrix& A, const Matrix& B, const Matrix& dy) {
    if (dy.rows() != A.rows() || dy.cols() != B.cols()) {
        throw std::invalid_argument(
            "multiply_backward: dy must be " + std::to_string(A.rows()) + "x" +
            std::to_string(B.cols()) + ", got " + shape(dy) + "."
        );
    }

    // C = A B  =>  dA = dC B^T,  dB = A^T dC
    return {multiply(dy, transpose(B)), multiply(transpose(A), dy)};
}

Matrix sum_rows(const Matrix& A) {
    Matrix result(1, A.cols());

    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {
            result(0, j) += A(i, j);
        }
    }

    return result;
}

LinearGrads linear_backward(const Matrix& input, const Matrix& weights,
                            const Matrix& dy) {
    MultiplyGrads g = multiply_backward(input, weights, dy);
    return {g.dA, g.dB, sum_rows(dy)};
}

Matrix gelu_backward(const Matrix& x, const Matrix& dy) {
    require_same_shape(x, dy, "gelu_backward");

    // d/dx of 0.5 x (1 + tanh(u)),  u = k (x + c x^3)
    const double k = std::sqrt(2.0 / 3.14159265358979323846);
    const double c = 0.044715;
    Matrix dx(x.rows(), x.cols());

    for (std::size_t i = 0; i < x.rows(); i++) {
        for (std::size_t j = 0; j < x.cols(); j++) {
            double v = x(i, j);
            double t = std::tanh(k * (v + c * v * v * v));
            double du = k * (1.0 + 3.0 * c * v * v);
            double d = 0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * du;
            dx(i, j) = dy(i, j) * d;
        }
    }

    return dx;
}

LayerNormGrads layer_norm_backward(const Matrix& x, const Matrix& gamma,
                                   const Matrix& dy, double eps) {
    require_same_shape(x, dy, "layer_norm_backward");
    if (gamma.rows() != 1 || gamma.cols() != x.cols()) {
        throw std::invalid_argument(
            "layer_norm_backward: gamma must be 1x" + std::to_string(x.cols()) +
            ", got " + shape(gamma) + "."
        );
    }

    const std::size_t cols = x.cols();
    const double n = static_cast<double>(cols);
    Matrix dx(x.rows(), cols);
    Matrix dgamma(1, cols);
    Matrix dbeta(1, cols);
    std::vector<double> xhat(cols), dxhat(cols);

    for (std::size_t i = 0; i < x.rows(); i++) {
        // Recompute the forward pass for this row.
        double mean = 0.0;
        for (std::size_t j = 0; j < cols; j++) mean += x(i, j);
        mean /= n;

        double var = 0.0;
        for (std::size_t j = 0; j < cols; j++) {
            double d = x(i, j) - mean;
            var += d * d;
        }
        var /= n;
        double inv_std = 1.0 / std::sqrt(var + eps);

        double sum_dxhat = 0.0, sum_dxhat_xhat = 0.0;
        for (std::size_t j = 0; j < cols; j++) {
            xhat[j] = (x(i, j) - mean) * inv_std;
            dxhat[j] = dy(i, j) * gamma(0, j);
            sum_dxhat += dxhat[j];
            sum_dxhat_xhat += dxhat[j] * xhat[j];

            dgamma(0, j) += dy(i, j) * xhat[j];
            dbeta(0, j) += dy(i, j);
        }

        // Standard layer-norm gradient: the mean and variance depend on
        // every element of the row, which gives the two subtracted terms.
        for (std::size_t j = 0; j < cols; j++) {
            dx(i, j) = inv_std / n *
                       (n * dxhat[j] - sum_dxhat - xhat[j] * sum_dxhat_xhat);
        }
    }

    return {dx, dgamma, dbeta};
}

Matrix embed_backward(const Matrix& dy, const std::vector<std::size_t>& ids,
                      std::size_t vocab_size) {
    if (dy.rows() != ids.size()) {
        throw std::invalid_argument(
            "embed_backward: need one id per row of dy, got " +
            std::to_string(ids.size()) + " ids for " + shape(dy) + "."
        );
    }

    Matrix dtable(vocab_size, dy.cols());

    for (std::size_t k = 0; k < ids.size(); k++) {
        if (ids[k] >= vocab_size) {
            throw std::out_of_range(
                "embed_backward: id " + std::to_string(ids[k]) +
                " is outside the vocabulary (size " +
                std::to_string(vocab_size) + ")."
            );
        }
        for (std::size_t j = 0; j < dy.cols(); j++) {
            dtable(ids[k], j) += dy(k, j);
        }
    }

    return dtable;
}
