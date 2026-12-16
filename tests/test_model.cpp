#undef NDEBUG  // keep asserts on even in optimized builds
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

#include "model.h"
#include "tokenizer.h"

static bool near(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) < tol;
}

static bool near(const Matrix& A, const Matrix& B, double tol = 1e-9) {
    if (A.rows() != B.rows() || A.cols() != B.cols()) return false;
    for (std::size_t i = 0; i < A.rows(); i++)
        for (std::size_t j = 0; j < A.cols(); j++)
            if (!near(A(i, j), B(i, j), tol)) return false;
    return true;
}

template <typename F>
static bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

int main() {
    // causal_mask + softmax_rows: lower-triangular weights, rows sum to 1
    Matrix w = softmax_rows(causal_mask(Matrix{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}));
    assert(near(w(0, 0), 1.0) && w(0, 1) == 0.0 && w(0, 2) == 0.0);
    assert(w(1, 2) == 0.0);
    for (std::size_t i = 0; i < 3; i++)
        assert(near(w(i, 0) + w(i, 1) + w(i, 2), 1.0));
    assert(throws([] { causal_mask(Matrix{{1, 2}}); }));

    // Hand-checked example: X = I, all weights = I, so Q = K = V = I.
    // Row 0 sees only itself. Row 1 scores are (0, 1/sqrt2).
    Matrix I = Matrix{{1, 0}, {0, 1}};
    Matrix out = attention(I, I, I, I);
    double e = std::exp(1.0 / std::sqrt(2.0));
    assert(near(out, Matrix{{1, 0}, {1 / (1 + e), e / (1 + e)}}));

    // Shapes: 4 tokens, d_model 3, d_head 2, d_value 5
    std::mt19937 rng(42);
    Matrix X = Matrix::random(4, 3, rng, 1.0);
    Matrix Wq = Matrix::random(3, 2, rng, 1.0);
    Matrix Wk = Matrix::random(3, 2, rng, 1.0);
    Matrix Wv = Matrix::random(3, 5, rng, 1.0);
    Matrix y = attention(X, Wq, Wk, Wv);
    assert(y.rows() == 4 && y.cols() == 5);

    // First token only attends to itself, so its output is its own value row
    Matrix V = multiply(X, Wv);
    for (std::size_t j = 0; j < 5; j++) assert(near(y(0, j), V(0, j)));

    // Causality: changing the last token must not change earlier outputs
    Matrix X2 = X;
    for (std::size_t j = 0; j < 3; j++) X2(3, j) += 10.0;
    Matrix y2 = attention(X2, Wq, Wk, Wv);
    for (std::size_t i = 0; i < 3; i++)
        for (std::size_t j = 0; j < 5; j++) assert(y2(i, j) == y(i, j));
    assert(!near(y2(3, 0), y(3, 0)));

    // Mismatched Q/K widths are rejected
    assert(throws([&] { attention(X, Wq, Matrix::random(3, 4, rng), Wv); }));

    // Multi-head: 5 tokens, d_model 4
    Matrix X4 = Matrix::random(5, 4, rng, 1.0);
    Matrix Q4 = Matrix::random(4, 4, rng, 1.0);
    Matrix K4 = Matrix::random(4, 4, rng, 1.0);
    Matrix V4 = Matrix::random(4, 4, rng, 1.0);
    Matrix O4 = Matrix::random(4, 4, rng, 1.0);
    Matrix I4 = Matrix{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};

    // One head with Wo = I is exactly single-head attention
    assert(near(multi_head_attention(X4, Q4, K4, V4, I4, 1),
                attention(X4, Q4, K4, V4)));

    // Two heads with Wo = I: each half equals single-head attention on that
    // half of the weight columns
    Matrix mh = multi_head_attention(X4, Q4, K4, V4, I4, 2);
    for (std::size_t h = 0; h < 2; h++) {
        Matrix expect = attention(X4, slice_cols(Q4, 2 * h, 2),
                                  slice_cols(K4, 2 * h, 2), slice_cols(V4, 2 * h, 2));
        assert(near(slice_cols(mh, 2 * h, 2), expect));
    }

    // Wo is applied after joining the heads
    assert(near(multi_head_attention(X4, Q4, K4, V4, O4, 2), multiply(mh, O4)));

    // Shape and causality
    Matrix m1 = multi_head_attention(X4, Q4, K4, V4, O4, 4);
    assert(m1.rows() == 5 && m1.cols() == 4);
    Matrix X4b = X4;
    for (std::size_t j = 0; j < 4; j++) X4b(4, j) -= 7.0;
    Matrix m2 = multi_head_attention(X4b, Q4, K4, V4, O4, 4);
    for (std::size_t i = 0; i < 4; i++)
        for (std::size_t j = 0; j < 4; j++) assert(m2(i, j) == m1(i, j));

    // Bad head counts and weight shapes are rejected
    assert(throws([&] { multi_head_attention(X4, Q4, K4, V4, O4, 3); }));
    assert(throws([&] { multi_head_attention(X4, Q4, K4, V4, O4, 0); }));
    assert(throws([&] { multi_head_attention(X4, Q4, K4, Wv, O4, 2); }));

    // Feed-forward is linear -> gelu -> linear
    Matrix W1 = Matrix::random(4, 16, rng, 1.0), b1 = Matrix::random(1, 16, rng, 1.0);
    Matrix W2 = Matrix::random(16, 4, rng, 1.0), b2 = Matrix::random(1, 4, rng, 1.0);
    assert(near(feed_forward(X4, W1, b1, W2, b2),
                linear(gelu(linear(X4, W1, b1)), W2, b2)));

    // Block with all-zero weights changes nothing: both added terms are 0
    TransformerBlock zero_block(4);
    assert(near(transformer_block(X4, zero_block, 2), X4));

    // Random block: hand-assembled steps match, shape is kept
    TransformerBlock block = TransformerBlock::random(4, rng, 0.5);
    assert(block.d_model() == 4 && block.W1.cols() == 16 && block.W2.rows() == 16);
    Matrix tb = transformer_block(X4, block, 2);
    Matrix h1 = X4 + multi_head_attention(layer_norm(X4, block.ln1_gamma, block.ln1_beta),
                                          block.Wq, block.Wk, block.Wv, block.Wo, 2);
    Matrix h2 = h1 + feed_forward(layer_norm(h1, block.ln2_gamma, block.ln2_beta),
                                  block.W1, block.b1, block.W2, block.b2);
    assert(near(tb, h2));
    assert(tb.rows() == 5 && tb.cols() == 4);

    // Same seed gives the same block
    std::mt19937 ra(7), rb(7);
    assert(near(TransformerBlock::random(4, ra).Wq, TransformerBlock::random(4, rb).Wq));

    // Causality survives the whole block
    Matrix tb2 = transformer_block(X4b, block, 2);
    for (std::size_t i = 0; i < 4; i++)
        for (std::size_t j = 0; j < 4; j++) assert(tb2(i, j) == tb(i, j));

    // Wrong input width or head count is rejected
    assert(throws([&] { transformer_block(X, block, 2); }));
    assert(throws([&] { transformer_block(X4, block, 3); }));

    // ---- Full GPT forward pass ----
    GPTConfig cfg{6, 4, 2, 2, 8};  // vocab 6, d_model 4, 2 heads, 2 layers, 8 positions

    // Bad configs are rejected
    assert(throws([&] { GPT(GPTConfig{6, 4, 3, 2, 8}); }));
    assert(throws([&] { GPT(GPTConfig{6, 4, 2, 0, 8}); }));

    // Shape: tokens x vocab_size
    GPT gpt = GPT::random(cfg, rng, 0.5);
    assert(gpt.blocks.size() == 2);
    std::vector<std::size_t> ids = {1, 5, 0, 3};
    Matrix logits = gpt_forward(gpt, ids);
    assert(logits.rows() == 4 && logits.cols() == 6);

    // Hand-assembled forward pass matches
    Matrix hx = embed(gpt.token_emb, ids) + slice_rows(gpt.pos_emb, 0, 4);
    for (const TransformerBlock& b : gpt.blocks) hx = transformer_block(hx, b, 2);
    assert(near(logits, multiply(layer_norm(hx, gpt.lnf_gamma, gpt.lnf_beta), gpt.W_out)));

    // With zero blocks the model is embed -> layer norm -> W_out
    GPT plain = gpt;
    for (TransformerBlock& b : plain.blocks) b = TransformerBlock(4);
    Matrix pe = embed(plain.token_emb, ids) + slice_rows(plain.pos_emb, 0, 4);
    assert(near(gpt_forward(plain, ids),
                multiply(layer_norm(pe, plain.lnf_gamma, plain.lnf_beta), plain.W_out)));

    // Causality through the whole model
    Matrix logits2 = gpt_forward(gpt, {1, 5, 0, 4});
    for (std::size_t i = 0; i < 3; i++)
        for (std::size_t j = 0; j < 6; j++) assert(logits2(i, j) == logits(i, j));

    // Too many tokens, no tokens, or an id outside the vocab are rejected
    assert(throws([&] { gpt_forward(gpt, std::vector<std::size_t>(9, 0)); }));
    assert(throws([&] { gpt_forward(gpt, {}); }));
    assert(throws([&] { gpt_forward(gpt, {6}); }));

    // End to end: text -> ids -> logits -> next-character probabilities
    CharTokenizer tok("hello world");
    GPTConfig tcfg{tok.vocab_size(), 8, 2, 1, 16};
    GPT tgpt = GPT::random(tcfg, rng);
    Matrix tl = gpt_forward(tgpt, tok.encode("hello"));
    Matrix next = softmax(transpose(slice_rows(tl, tl.rows() - 1, 1)));
    double total = 0.0;
    for (std::size_t i = 0; i < next.rows(); i++) total += next(i, 0);
    assert(next.rows() == tok.vocab_size() && near(total, 1.0));

    // ---- generate ----
    GPT small = GPT::random(GPTConfig{6, 8, 2, 1, 4}, rng, 0.5);
    std::mt19937 g1(3), g2(3);
    std::vector<std::size_t> out1 = generate(small, {2, 5}, 10, g1);
    assert(out1.size() == 12 && out1[0] == 2 && out1[1] == 5);  // prompt kept
    for (std::size_t id : out1) assert(id < 6);
    assert(out1 == generate(small, {2, 5}, 10, g2));            // same seed, same text
    // Temperature 0 picks the top logit every step
    std::vector<std::size_t> greedy = generate(small, {1}, 6, g1, 0.0);
    for (std::size_t k = 1; k < greedy.size(); k++) {
        std::size_t s = k > 4 ? k - 4 : 0;
        std::vector<std::size_t> ctx(greedy.begin() + s, greedy.begin() + k);
        Matrix lg = gpt_forward(small, ctx);
        for (std::size_t j = 0; j < 6; j++) assert(lg(lg.rows() - 1, j) <= lg(lg.rows() - 1, greedy[k]));
    }
    // Longer than max_seq_len works (only the last 4 tokens are used)
    assert(generate(small, {0, 1, 2, 3, 4}, 3, g1).size() == 8);
    // Stop token: ends right after the model produces it
    for (std::size_t stop = 0; stop < 6; stop++) {
        std::mt19937 gs(stop);
        std::vector<std::size_t> s = generate(small, {2}, 50, gs, 1.0, stop);
        std::size_t produced = s.size() - 1;
        assert(produced >= 1 && produced <= 50);
        // Stopped at the first occurrence, or hit the limit without one
        for (std::size_t k = 1; k + 1 < s.size(); k++) assert(s[k] != stop);
        assert(s.back() == stop || produced == 50);
    }
    // A stop token in the prompt doesn't count, only new tokens do
    std::mt19937 gp(1);
    assert(generate(small, {3, 3}, 5, gp, 1.0, 3).size() >= 3);

    assert(throws([&] { generate(small, {}, 3, g1); }));
    assert(throws([&] { generate(small, {0}, 3, g1, -1.0); }));

    std::cout << "All model tests passed.\n";
    return 0;
}
