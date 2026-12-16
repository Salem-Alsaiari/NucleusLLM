#ifndef MODEL_H
#define MODEL_H

#include "matrix.h"

#include <cstddef>
#include <optional>
#include <random>
#include <vector>

// Single-head causal self-attention.
//   X:  tokens x d_model
//   Wq, Wk: d_model x d_head
//   Wv: d_model x d_value
// Returns tokens x d_value. Row i only depends on rows 0..i of X.
Matrix attention(const Matrix& X, const Matrix& Wq,
                 const Matrix& Wk, const Matrix& Wv);

// Attention weights of one causal head: softmax(mask(Q K^T / sqrt(d_head))).
// Row i holds how much position i looks at each position 0..i.
Matrix attention_weights(const Matrix& Q, const Matrix& K);

// Multi-head causal self-attention.
//   X: tokens x d_model
//   Wq, Wk, Wv, Wo: d_model x d_model
// Each head uses its own block of d_model / num_heads columns of Q, K, V;
// head outputs are joined side by side and mixed by Wo.
// Returns tokens x d_model.
Matrix multi_head_attention(const Matrix& X, const Matrix& Wq,
                            const Matrix& Wk, const Matrix& Wv,
                            const Matrix& Wo, std::size_t num_heads);

// Batching: X can hold several windows (independent sequences of equal
// length) stacked on top of each other, num_windows of them. Everything
// except attention works row by row, so it doesn't care; attention runs
// separately inside each window, so no window sees another. One tall
// matrix makes every multiply big enough to split across threads.

// What a forward pass computed along the way ("activations"). Training
// keeps these so the backward pass can reuse them instead of recomputing.
struct AttentionCache {
    std::size_t num_windows;
    Matrix X, Q, K, V;          // input and its projections Q = X Wq, ...
    std::vector<Matrix> P;      // per window, per head (index w * heads + h):
                                // attention_weights of its Q, K
    Matrix joined;              // head outputs side by side, before Wo
    Matrix out;                 // joined Wo: the result
};

// multi_head_attention that also returns everything it computed.
// X.rows() must divide evenly by num_windows.
AttentionCache multi_head_attention_forward(const Matrix& X, const Matrix& Wq,
                                            const Matrix& Wk, const Matrix& Wv,
                                            const Matrix& Wo, std::size_t num_heads,
                                            std::size_t num_windows = 1);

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

// Activations of one block:
//   a = ln1(x)  (kept as attn.X);  h = x + attn.out
//   c = ln2(h);  f1 = c W1 + b1;  g = gelu(f1);  out = h + g W2 + b2
struct BlockCache {
    Matrix x;
    AttentionCache attn;
    Matrix h, c, f1, g, out;
};

// transformer_block that also returns everything it computed.
BlockCache transformer_block_forward(const Matrix& x, const TransformerBlock& block,
                                     std::size_t num_heads, std::size_t num_windows = 1);

// Size of a GPT model.
struct GPTConfig {
    std::size_t vocab_size;
    std::size_t d_model;
    std::size_t num_heads;     // must divide d_model
    std::size_t num_layers;
    std::size_t max_seq_len;   // longest input the position table covers
};

// All weights of a GPT model.
struct GPT {
    GPTConfig config;
    Matrix token_emb;                       // vocab_size x d_model
    Matrix pos_emb;                         // max_seq_len x d_model
    std::vector<TransformerBlock> blocks;   // num_layers of them
    Matrix lnf_gamma, lnf_beta;             // 1 x d_model, final layer norm
    Matrix W_out;                           // d_model x vocab_size

    // Checks the config. Layer norms are "no change"; everything else is 0.
    explicit GPT(const GPTConfig& config);

    // Same, but embeddings, block weights and W_out are random.
    static GPT random(const GPTConfig& config, std::mt19937& rng,
                      double stddev = 0.02);
};

// Runs the model on token ids. Returns logits: tokens x vocab_size, where
// row i scores every possible token to come after ids[0..i].
Matrix gpt_forward(const GPT& model, const std::vector<std::size_t>& ids);

// Activations of a whole forward pass.
struct GPTCache {
    std::vector<std::size_t> ids;
    std::size_t num_windows;
    std::vector<BlockCache> blocks;
    Matrix x;        // last block's output
    Matrix xf;       // layer_norm(x) with lnf
    Matrix logits;   // xf W_out
};

// gpt_forward that also returns everything it computed. ids may be
// num_windows windows of equal length (at most max_seq_len) back to back;
// each starts again at position 0, and logits come out stacked the same way.
GPTCache gpt_forward_cached(const GPT& model, const std::vector<std::size_t>& ids,
                            std::size_t num_windows = 1);

// Every weight matrix of the model, in a fixed order. Two models with the
// same config list matching matrices at the same index, so a model, its
// gradients and optimizer state can be walked side by side.
std::vector<Matrix*> parameters(GPT& model);
std::vector<const Matrix*> parameters(const GPT& model);

// Continues prompt (token ids, at least one) by up to num_tokens sampled
// tokens and returns prompt + new tokens. If stop_token is given, generation
// ends right after the model produces it (it is included in the result), so
// the model decides where the text ends; num_tokens is then just a limit. Each step feeds the last max_seq_len tokens
// to the model and samples from softmax(logits / temperature) of the last
// row. temperature 0 always takes the most likely token; lower values are
// safer and more repetitive, higher values more varied.
std::vector<std::size_t> generate(const GPT& model, std::vector<std::size_t> prompt,
                                  std::size_t num_tokens, std::mt19937& rng,
                                  double temperature = 1.0,
                                  std::optional<std::size_t> stop_token = std::nullopt);

#endif
