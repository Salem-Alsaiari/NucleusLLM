#include "model.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

// Causal attention on already-projected Q, K, V (one head).
static Matrix attend(const Matrix& Q, const Matrix& K, const Matrix& V) {
    // Dividing by sqrt(d_head) keeps scores from growing with the head size,
    // which would make softmax put nearly all weight on one token.
    double d_head = static_cast<double>(Q.cols());
    Matrix scores = scale(multiply(Q, transpose(K)), 1.0 / std::sqrt(d_head));

    Matrix weights = softmax_rows(causal_mask(scores));

    return multiply(weights, V);
}

Matrix attention(const Matrix& X, const Matrix& Wq,
                 const Matrix& Wk, const Matrix& Wv) {
    if (Wq.cols() != Wk.cols()) {
        throw std::invalid_argument(
            "attention: Wq and Wk must have the same number of columns, got " +
            std::to_string(Wq.cols()) + " and " + std::to_string(Wk.cols()) + "."
        );
    }

    return attend(multiply(X, Wq), multiply(X, Wk), multiply(X, Wv));
}

Matrix multi_head_attention(const Matrix& X, const Matrix& Wq,
                            const Matrix& Wk, const Matrix& Wv,
                            const Matrix& Wo, std::size_t num_heads) {
    const std::size_t d_model = X.cols();

    if (num_heads == 0 || d_model % num_heads != 0) {
        throw std::invalid_argument(
            "multi_head_attention: d_model " + std::to_string(d_model) +
            " must divide evenly by num_heads " + std::to_string(num_heads) + "."
        );
    }

    for (const Matrix* W : {&Wq, &Wk, &Wv, &Wo}) {
        if (W->rows() != d_model || W->cols() != d_model) {
            throw std::invalid_argument(
                "multi_head_attention: Wq, Wk, Wv and Wo must be " +
                std::to_string(d_model) + "x" + std::to_string(d_model) +
                ", got " + std::to_string(W->rows()) + "x" +
                std::to_string(W->cols()) + "."
            );
        }
    }

    Matrix Q = multiply(X, Wq);
    Matrix K = multiply(X, Wk);
    Matrix V = multiply(X, Wv);

    const std::size_t d_head = d_model / num_heads;
    std::vector<Matrix> heads;
    heads.reserve(num_heads);

    for (std::size_t h = 0; h < num_heads; h++) {
        std::size_t start = h * d_head;
        heads.push_back(attend(slice_cols(Q, start, d_head),
                               slice_cols(K, start, d_head),
                               slice_cols(V, start, d_head)));
    }

    return multiply(concat_cols(heads), Wo);
}
