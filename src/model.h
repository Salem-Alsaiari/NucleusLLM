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

#endif
