#ifndef MODEL_H
#define MODEL_H

#include "matrix.h"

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

#endif
