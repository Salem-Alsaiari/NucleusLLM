#ifndef BACKWARD_H
#define BACKWARD_H

// Loss and backward passes (gradients) for training.
// Convention: dy is dLoss/d(output) of the forward function; each backward
// returns dLoss/d(each input), same shapes as those inputs.

#include <cstddef>
#include <vector>

#include "matrix.h"
#include "model.h"

// Mean cross-entropy: average over rows of -log(softmax(logits row)[target]).
// logits is tokens x vocab_size, one target id per row.
double cross_entropy(const Matrix& logits, const std::vector<std::size_t>& targets);

// dLoss/dlogits of cross_entropy: (softmax_rows(logits) - one_hot) / rows.
Matrix cross_entropy_backward(const Matrix& logits,
                              const std::vector<std::size_t>& targets);

// C = A * B
struct MultiplyGrads { Matrix dA, dB; };
MultiplyGrads multiply_backward(const Matrix& A, const Matrix& B, const Matrix& dy);

// Column sums: 1 x cols. The gradient of a bias added to every row.
Matrix sum_rows(const Matrix& A);

// y = input * weights + bias
struct LinearGrads { Matrix dinput, dweights, dbias; };
LinearGrads linear_backward(const Matrix& input, const Matrix& weights,
                            const Matrix& dy);

// y = gelu(x); x is the forward input.
Matrix gelu_backward(const Matrix& x, const Matrix& dy);

// y = layer_norm(x, gamma, beta, eps)
struct LayerNormGrads { Matrix dx, dgamma, dbeta; };
LayerNormGrads layer_norm_backward(const Matrix& x, const Matrix& gamma,
                                   const Matrix& dy, double eps = 1e-5);

// y = embed(table, ids). Returns d(table): vocab_size x d_model; a token
// that appears several times gets the sum of its rows' gradients.
Matrix embed_backward(const Matrix& dy, const std::vector<std::size_t>& ids,
                      std::size_t vocab_size);

// y = softmax_rows(x); takes the forward OUTPUT y. Entries where y is 0
// (masked by causal_mask) get gradient 0.
Matrix softmax_rows_backward(const Matrix& y, const Matrix& dy);

// y = attention(X, Wq, Wk, Wv)
struct AttentionGrads { Matrix dX, dWq, dWk, dWv; };
AttentionGrads attention_backward(const Matrix& X, const Matrix& Wq,
                                  const Matrix& Wk, const Matrix& Wv,
                                  const Matrix& dy);

// y = multi_head_attention(X, Wq, Wk, Wv, Wo, num_heads)
// The first form reruns the forward pass; the second reuses the activations
// multi_head_attention_forward saved (what training uses). Same for the
// block and GPT backward passes below.
struct MultiHeadGrads { Matrix dX, dWq, dWk, dWv, dWo; };
MultiHeadGrads multi_head_attention_backward(const Matrix& X, const Matrix& Wq,
                                             const Matrix& Wk, const Matrix& Wv,
                                             const Matrix& Wo, std::size_t num_heads,
                                             const Matrix& dy);
MultiHeadGrads multi_head_attention_backward(const AttentionCache& cache,
                                             const Matrix& Wq, const Matrix& Wk,
                                             const Matrix& Wv, const Matrix& Wo,
                                             std::size_t num_heads, const Matrix& dy);

// y = transformer_block(x, block, num_heads). The gradients for the
// block's weights come back in a TransformerBlock, so every weight's
// gradient sits in the field with the same name.
struct TransformerBlockGrads { Matrix dx; TransformerBlock dblock; };
TransformerBlockGrads transformer_block_backward(const Matrix& x,
                                                 const TransformerBlock& block,
                                                 std::size_t num_heads,
                                                 const Matrix& dy);
TransformerBlockGrads transformer_block_backward(const BlockCache& cache,
                                                 const TransformerBlock& block,
                                                 std::size_t num_heads,
                                                 const Matrix& dy);

// logits = gpt_forward(model, ids). Returns every weight's gradient in a
// GPT with the same shapes (grads.W_out is dLoss/dW_out, and so on).
GPT gpt_backward(const GPT& model, const std::vector<std::size_t>& ids,
                 const Matrix& dlogits);
GPT gpt_backward(const GPT& model, const GPTCache& cache, const Matrix& dlogits);

// One training step's worth of math: forward, cross-entropy against
// targets (the next token for each position), and all gradients.
// ids and targets may hold num_windows equal windows back to back (see
// gpt_forward_cached); the loss is then the mean over all of them, so it
// equals the average of each window's own loss, and the same for gradients.
struct LossAndGrads { double loss; GPT grads; };
LossAndGrads gpt_loss_and_grads(const GPT& model,
                                const std::vector<std::size_t>& ids,
                                const std::vector<std::size_t>& targets,
                                std::size_t num_windows = 1);

#endif
