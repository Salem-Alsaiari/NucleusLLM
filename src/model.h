#ifndef MODEL_H
#define MODEL_H

#include "matrix.h"

#include <cstddef>
#include <random>

// Single-head causal self-attention.
//   X:  tokens x d_model
//   Wq, Wk: d_model x d_head
//   Wv: d_model x d_value
// Returns tokens x d_value. Row i only depends on rows 0..i of X.
Matrix attention(const Matrix& X, const Matrix& Wq,
                 const Matrix& Wk, const Matrix& Wv);

// Multi-head causal self-attention.
//   X: tokens x d_model
//   Wq, Wk, Wv, Wo: d_model x d_model
// Each head uses its own block of d_model / num_heads columns of Q, K, V;
// head outputs are joined side by side and mixed by Wo.
// Returns tokens x d_model.
Matrix multi_head_attention(const Matrix& X, const Matrix& Wq,
                            const Matrix& Wk, const Matrix& Wv,
                            const Matrix& Wo, std::size_t num_heads);

// Weights for one GPT-2 style transformer block (pre-layer-norm).
struct TransformerBlock {
    Matrix ln1_gamma, ln1_beta;     // 1 x d_model
    Matrix Wq, Wk, Wv, Wo;          // d_model x d_model
    Matrix ln2_gamma, ln2_beta;     // 1 x d_model
    Matrix W1, b1;                  // d_model x 4*d_model, 1 x 4*d_model
    Matrix W2, b2;                  // 4*d_model x d_model, 1 x d_model

    // Layer norms start as "no change" (gamma 1, beta 0); everything else 0.
    explicit TransformerBlock(std::size_t d_model);

    // Layer norms as above; weight matrices random with the given stddev,
    // biases 0.
    static TransformerBlock random(std::size_t d_model, std::mt19937& rng,
                                   double stddev = 0.02);

    std::size_t d_model() const;
};

// Position-wise feed-forward: linear -> GELU -> linear.
Matrix feed_forward(const Matrix& x, const Matrix& W1, const Matrix& b1,
                    const Matrix& W2, const Matrix& b2);

// x + attention(layer_norm(x)), then + feed_forward(layer_norm(...)).
// x is tokens x d_model; returns the same shape.
Matrix transformer_block(const Matrix& x, const TransformerBlock& block,
                         std::size_t num_heads);

#endif
