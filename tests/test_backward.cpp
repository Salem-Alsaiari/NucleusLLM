#include "test_util.h"

#include <iostream>
#include <random>
#include <vector>

#include "backward.h"
#include "model.h"

int main() {
    std::mt19937 rng(123);
    // Float gradients vs. a float finite difference: agree to ~2 digits.
    // Real bugs give errors near 100%, so this still catches them.
    const double tol = 1e-2;

    // ---- Cross-entropy ----
    // Uniform logits: loss is log(vocab_size)
    Matrix flat(2, 4);
    assert(near(cross_entropy(flat, {0, 3}), std::log(4.0)));
    // Confident and right: loss ~0. Confident and wrong: loss ~ the gap.
    assert(near(cross_entropy(Matrix{{50, 0, 0}}, {0}), 0.0));
    assert(near(cross_entropy(Matrix{{50, 0, 0}}, {1}), 50.0));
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

    // ---- softmax_rows (plain and with the causal mask) ----
    Matrix sx = Matrix::random(4, 4, rng, 2.0);
    Matrix sR = Matrix::random(4, 4, rng, 1.0);
    assert(near(softmax_rows_backward(softmax_rows(sx), sR), numerical_grad(
        [&](const Matrix& X) { return weighted_sum(softmax_rows(X), sR); }, sx), tol));
    Matrix sdm = softmax_rows_backward(softmax_rows(causal_mask(sx)), sR);
    assert(near(sdm, numerical_grad(
        [&](const Matrix& X) { return weighted_sum(softmax_rows(causal_mask(X)), sR); }, sx), tol));
    assert(sdm(0, 1) == 0.0 && sdm(0, 3) == 0.0);  // masked: no gradient, no NaN

    // ---- single-head attention ----
    Matrix aX = Matrix::random(5, 4, rng, 1.0);
    Matrix aWq = Matrix::random(4, 3, rng, 0.7);
    Matrix aWk = Matrix::random(4, 3, rng, 0.7);
    Matrix aWv = Matrix::random(4, 2, rng, 0.7);
    Matrix aR = Matrix::random(5, 2, rng, 1.0);
    AttentionGrads ag = attention_backward(aX, aWq, aWk, aWv, aR);
    assert(near(ag.dX, numerical_grad(
        [&](const Matrix& M) { return weighted_sum(attention(M, aWq, aWk, aWv), aR); }, aX), tol));
    assert(near(ag.dWq, numerical_grad(
        [&](const Matrix& M) { return weighted_sum(attention(aX, M, aWk, aWv), aR); }, aWq), tol));
    assert(near(ag.dWk, numerical_grad(
        [&](const Matrix& M) { return weighted_sum(attention(aX, aWq, M, aWv), aR); }, aWk), tol));
    assert(near(ag.dWv, numerical_grad(
        [&](const Matrix& M) { return weighted_sum(attention(aX, aWq, aWk, M), aR); }, aWv), tol));
    assert(throws([&] { attention_backward(aX, aWq, aWk, aWv, Matrix(5, 3)); }));

    // Causality in reverse: output row 0 only depends on input row 0, so a
    // gradient on output row 0 alone must give zero gradient to later inputs.
    Matrix first_only(5, 2);
    first_only(0, 0) = 1.0;
    Matrix dfirst = attention_backward(aX, aWq, aWk, aWv, first_only).dX;
    for (std::size_t i = 1; i < 5; i++)
        for (std::size_t j = 0; j < 4; j++) assert(dfirst(i, j) == 0.0);

    // ---- multi-head attention ----
    Matrix mX = Matrix::random(5, 4, rng, 1.0);
    Matrix mWq = Matrix::random(4, 4, rng, 0.7);
    Matrix mWk = Matrix::random(4, 4, rng, 0.7);
    Matrix mWv = Matrix::random(4, 4, rng, 0.7);
    Matrix mWo = Matrix::random(4, 4, rng, 0.7);
    Matrix mR = Matrix::random(5, 4, rng, 1.0);
    for (std::size_t heads : {1, 2, 4}) {
        auto f = [&](const Matrix& X, const Matrix& Wq, const Matrix& Wk,
                     const Matrix& Wv, const Matrix& Wo) {
            return weighted_sum(multi_head_attention(X, Wq, Wk, Wv, Wo, heads), mR);
        };
        MultiHeadGrads mg2 = multi_head_attention_backward(mX, mWq, mWk, mWv, mWo, heads, mR);
        assert(near(mg2.dX, numerical_grad(
            [&](const Matrix& M) { return f(M, mWq, mWk, mWv, mWo); }, mX), tol));
        assert(near(mg2.dWq, numerical_grad(
            [&](const Matrix& M) { return f(mX, M, mWk, mWv, mWo); }, mWq), tol));
        assert(near(mg2.dWk, numerical_grad(
            [&](const Matrix& M) { return f(mX, mWq, M, mWv, mWo); }, mWk), tol));
        assert(near(mg2.dWv, numerical_grad(
            [&](const Matrix& M) { return f(mX, mWq, mWk, M, mWo); }, mWv), tol));
        assert(near(mg2.dWo, numerical_grad(
            [&](const Matrix& M) { return f(mX, mWq, mWk, mWv, M); }, mWo), tol));
    }
    assert(throws([&] { multi_head_attention_backward(mX, mWq, mWk, mWv, mWo, 3, mR); }));
    assert(throws([&] { multi_head_attention_backward(mX, mWq, mWk, mWv, mWo, 2, aR); }));

    // ---- transformer block ----
    // Every weight random (including layer norms and biases) so each one
    // actually matters in the check.
    TransformerBlock tblock = TransformerBlock::random(4, rng, 0.5);
    tblock.ln1_gamma = Matrix::random(1, 4, rng, 1.0);
    tblock.ln1_beta = Matrix::random(1, 4, rng, 1.0);
    tblock.ln2_gamma = Matrix::random(1, 4, rng, 1.0);
    tblock.ln2_beta = Matrix::random(1, 4, rng, 1.0);
    tblock.b1 = Matrix::random(1, 16, rng, 0.5);
    tblock.b2 = Matrix::random(1, 4, rng, 0.5);

    Matrix tX = Matrix::random(5, 4, rng, 1.0);
    Matrix tR = Matrix::random(5, 4, rng, 1.0);
    TransformerBlockGrads tg = transformer_block_backward(tX, tblock, 2, tR);

    assert(near(tg.dx, numerical_grad(
        [&](const Matrix& M) { return weighted_sum(transformer_block(M, tblock, 2), tR); }, tX), tol));

    Matrix TransformerBlock::* fields[] = {
        &TransformerBlock::ln1_gamma, &TransformerBlock::ln1_beta,
        &TransformerBlock::Wq, &TransformerBlock::Wk,
        &TransformerBlock::Wv, &TransformerBlock::Wo,
        &TransformerBlock::ln2_gamma, &TransformerBlock::ln2_beta,
        &TransformerBlock::W1, &TransformerBlock::b1,
        &TransformerBlock::W2, &TransformerBlock::b2,
    };
    for (Matrix TransformerBlock::* field : fields) {
        auto loss = [&](const Matrix& M) {
            TransformerBlock b = tblock;
            b.*field = M;
            return weighted_sum(transformer_block(tX, b, 2), tR);
        };
        assert(near(tg.dblock.*field, numerical_grad(loss, tblock.*field), tol));
    }
    assert(throws([&] { transformer_block_backward(tX, tblock, 2, Matrix(5, 3)); }));

    // ---- full model ----
    GPTConfig gcfg{5, 4, 2, 2, 6};  // vocab 5, d_model 4, 2 heads, 2 layers, 6 positions
    GPT gpt = GPT::random(gcfg, rng, 0.5);
    gpt.lnf_gamma = Matrix::random(1, 4, rng, 1.0);
    gpt.lnf_beta = Matrix::random(1, 4, rng, 1.0);
    for (TransformerBlock& b : gpt.blocks) {
        b.ln1_gamma = Matrix::random(1, 4, rng, 1.0);
        b.ln2_beta = Matrix::random(1, 4, rng, 1.0);
        b.b1 = Matrix::random(1, 16, rng, 0.5);
    }

    std::vector<std::size_t> gids = {3, 1, 4, 1};       // 4 of 6 positions used
    std::vector<std::size_t> gtargets = {1, 4, 1, 0};
    LossAndGrads lg2 = gpt_loss_and_grads(gpt, gids, gtargets);
    assert(near(lg2.loss, cross_entropy(gpt_forward(gpt, gids), gtargets)));
    const GPT& G = lg2.grads;

    auto model_loss = [&](const GPT& m) {
        return cross_entropy(gpt_forward(m, gids), gtargets);
    };
    Matrix GPT::* top_fields[] = {&GPT::token_emb, &GPT::pos_emb, &GPT::lnf_gamma,
                                  &GPT::lnf_beta, &GPT::W_out};
    for (Matrix GPT::* field : top_fields) {
        auto loss = [&](const Matrix& M) { GPT m = gpt; m.*field = M; return model_loss(m); };
        assert(near(G.*field, numerical_grad(loss, gpt.*field), tol));
    }
    for (std::size_t l = 0; l < gpt.blocks.size(); l++) {
        for (Matrix TransformerBlock::* field : fields) {
            auto loss = [&](const Matrix& M) {
                GPT m = gpt;
                m.blocks[l].*field = M;
                return model_loss(m);
            };
            assert(near(G.blocks[l].*field, numerical_grad(loss, gpt.blocks[l].*field), tol));
        }
    }
    // Unused positions and tokens get exactly zero gradient
    for (std::size_t j = 0; j < 4; j++) {
        assert(G.pos_emb(4, j) == 0.0 && G.pos_emb(5, j) == 0.0);
        assert(G.token_emb(2, j) == 0.0);  // token 2 never appears
    }
    assert(throws([&] { gpt_backward(gpt, gids, Matrix(4, 3)); }));
    assert(throws([&] { gpt_loss_and_grads(gpt, gids, {1, 2}); }));

    // Batching: 3 windows of 3 tokens stacked into one call give the same
    // logits, mean loss and mean gradients as 3 separate calls.
    {
        const std::vector<std::vector<std::size_t>> win_ids = {{0, 1, 2}, {3, 4, 0}, {2, 2, 1}};
        const std::vector<std::vector<std::size_t>> win_tgt = {{1, 2, 3}, {4, 0, 1}, {2, 1, 0}};
        std::vector<std::size_t> all_ids, all_tgt;
        for (std::size_t w = 0; w < 3; w++) {
            all_ids.insert(all_ids.end(), win_ids[w].begin(), win_ids[w].end());
            all_tgt.insert(all_tgt.end(), win_tgt[w].begin(), win_tgt[w].end());
        }

        Matrix batched = gpt_forward_cached(gpt, all_ids, 3).logits;
        for (std::size_t w = 0; w < 3; w++) {
            assert(near(slice_rows(batched, 3 * w, 3), gpt_forward(gpt, win_ids[w])));
        }

        LossAndGrads together = gpt_loss_and_grads(gpt, all_ids, all_tgt, 3);
        double mean_loss = 0.0;
        GPT mean_grads(gcfg);
        std::vector<Matrix*> sum = parameters(mean_grads);
        for (Matrix* p : sum) *p = Matrix(p->rows(), p->cols());  // GPT() sets gammas to 1
        for (std::size_t w = 0; w < 3; w++) {
            LossAndGrads one = gpt_loss_and_grads(gpt, win_ids[w], win_tgt[w]);
            mean_loss += one.loss / 3.0;
            std::vector<const Matrix*> g = parameters(static_cast<const GPT&>(one.grads));
            for (std::size_t k = 0; k < sum.size(); k++) *sum[k] += scale(*g[k], 1.0 / 3.0);
        }
        assert(near(together.loss, mean_loss));
        std::vector<const Matrix*> got = parameters(static_cast<const GPT&>(together.grads));
        for (std::size_t k = 0; k < sum.size(); k++) assert(near(*got[k], *sum[k], 1e-4));

        assert(throws([&] { gpt_forward_cached(gpt, all_ids, 2); }));  // 9 tokens, 2 windows
        assert(throws([&] { gpt_forward_cached(gpt, all_ids, 0); }));
        std::vector<std::size_t> too_long(14, 0);  // 2 windows of 7 > 6 positions
        assert(throws([&] { gpt_forward_cached(gpt, too_long, 2); }));
    }

    // One small gradient step downhill lowers the loss
    GPT stepped = gpt;
    stepped.W_out -= scale(G.W_out, 0.1);
    stepped.token_emb -= scale(G.token_emb, 0.1);
    assert(model_loss(stepped) < lg2.loss);

    std::cout << "All backward tests passed.\n";
    return 0;
}
