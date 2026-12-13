#include "model.h"

#include <cmath>
#include <stdexcept>
#include <string>

Matrix attention(const Matrix& X, const Matrix& Wq,
                 const Matrix& Wk, const Matrix& Wv) {
    if (Wq.cols() != Wk.cols()) {
        throw std::invalid_argument(
            "attention: Wq and Wk must have the same number of columns, got " +
            std::to_string(Wq.cols()) + " and " + std::to_string(Wk.cols()) + "."
        );
    }

    Matrix Q = multiply(X, Wq);
    Matrix K = multiply(X, Wk);
    Matrix V = multiply(X, Wv);

    // Dividing by sqrt(d_head) keeps scores from growing with the head size,
    // which would make softmax put nearly all weight on one token.
    double d_head = static_cast<double>(Q.cols());
    Matrix scores = scale(multiply(Q, transpose(K)), 1.0 / std::sqrt(d_head));

    Matrix weights = softmax_rows(causal_mask(scores));

    return multiply(weights, V);
}
