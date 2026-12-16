#include "backward.h"
#include "profile.h"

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
    PROF_SCOPE("cross_entropy");
    check_targets(logits, targets, "cross_entropy");

    double total = 0.0;

    for (std::size_t i = 0; i < logits.rows(); i++) {
        // -log softmax = log(sum exp) - logit, computed with the max
        // subtracted so exp() can't overflow.
        double max_value = logits(i, 0);
        for (std::size_t j = 1; j < logits.cols(); j++) {
            max_value = std::max<double>(max_value, logits(i, j));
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
    PROF_SCOPE("multiply_backward");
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
    PROF_SCOPE("linear_backward");
    MultiplyGrads g = multiply_backward(input, weights, dy);
    return {g.dA, g.dB, sum_rows(dy)};
}

Matrix gelu_backward(const Matrix& x, const Matrix& dy) {
    PROF_SCOPE("gelu_backward");
    require_same_shape(x, dy, "gelu_backward");

    // d/dx of 0.5 x (1 + tanh(u)),  u = k (x + c x^3)
    const Scalar k = static_cast<Scalar>(std::sqrt(2.0 / 3.14159265358979323846));
    const Scalar c = static_cast<Scalar>(0.044715);
    Matrix dx(x.rows(), x.cols());
    const Scalar* xs = x.data();
    const Scalar* dys = dy.data();
    Scalar* out = dx.data();
    const std::size_t n = x.rows() * x.cols();

    for (std::size_t e = 0; e < n; e++) {
        const Scalar v = xs[e];
        const Scalar t = std::tanh(k * (v + c * v * v * v));
        const Scalar du = k * (1 + 3 * c * v * v);
        const Scalar d = Scalar(0.5) * (1 + t) + Scalar(0.5) * v * (1 - t * t) * du;
        out[e] = dys[e] * d;
    }

    return dx;
}

LayerNormGrads layer_norm_backward(const Matrix& x, const Matrix& gamma,
                                   const Matrix& dy, double eps) {
    PROF_SCOPE("layer_norm_backward");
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

Matrix softmax_rows_backward(const Matrix& y, const Matrix& dy) {
    PROF_SCOPE("softmax_rows_backward");
    require_same_shape(y, dy, "softmax_rows_backward");

    // dx_j = y_j * (dy_j - sum_k dy_k y_k), per row
    Matrix dx(y.rows(), y.cols());

    for (std::size_t i = 0; i < y.rows(); i++) {
        double dot_row = 0.0;
        for (std::size_t j = 0; j < y.cols(); j++) dot_row += dy(i, j) * y(i, j);

        for (std::size_t j = 0; j < y.cols(); j++) {
            dx(i, j) = y(i, j) * (dy(i, j) - dot_row);
        }
    }

    return dx;
}

// Backward of one causal attention head on already-projected Q, K, V,
// where P = attention_weights(Q, K) was saved by the forward pass.
struct AttendGrads { Matrix dQ, dK, dV; };

static AttendGrads attend_backward(const Matrix& Q, const Matrix& K,
                                   const Matrix& V, const Matrix& P,
                                   const Matrix& dy) {
    const double s = 1.0 / std::sqrt(static_cast<double>(Q.cols()));

    // out = P V
    Matrix dP = multiply(dy, transpose(V));
    Matrix dV = multiply(transpose(P), dy);

    // P = softmax(mask(S)); masked entries have P = 0, so they get dS = 0.
    Matrix dS = softmax_rows_backward(P, dP);

    // S = s * Q K^T
    Matrix dQ = scale(multiply(dS, K), s);
    Matrix dK = scale(multiply(transpose(dS), Q), s);

    return {dQ, dK, dV};
}

AttentionGrads attention_backward(const Matrix& X, const Matrix& Wq,
                                  const Matrix& Wk, const Matrix& Wv,
                                  const Matrix& dy) {
    Matrix Q = multiply(X, Wq);
    Matrix K = multiply(X, Wk);
    Matrix V = multiply(X, Wv);

    if (dy.rows() != X.rows() || dy.cols() != V.cols()) {
        throw std::invalid_argument(
            "attention_backward: dy must be " + std::to_string(X.rows()) + "x" +
            std::to_string(V.cols()) + ", got " + shape(dy) + "."
        );
    }

    AttendGrads g = attend_backward(Q, K, V, attention_weights(Q, K), dy);

    // Q = X Wq etc.; X feeds all three, so its gradient is the sum.
    Matrix dX = multiply(g.dQ, transpose(Wq)) +
                multiply(g.dK, transpose(Wk)) +
                multiply(g.dV, transpose(Wv));

    return {dX,
            multiply(transpose(X), g.dQ),
            multiply(transpose(X), g.dK),
            multiply(transpose(X), g.dV)};
}

MultiHeadGrads multi_head_attention_backward(const Matrix& X, const Matrix& Wq,
                                             const Matrix& Wk, const Matrix& Wv,
                                             const Matrix& Wo, std::size_t num_heads,
                                             const Matrix& dy) {
    return multi_head_attention_backward(
        multi_head_attention_forward(X, Wq, Wk, Wv, Wo, num_heads),
        Wq, Wk, Wv, Wo, num_heads, dy);
}

MultiHeadGrads multi_head_attention_backward(const AttentionCache& cache,
                                             const Matrix& Wq, const Matrix& Wk,
                                             const Matrix& Wv, const Matrix& Wo,
                                             std::size_t num_heads, const Matrix& dy) {
    PROF_SCOPE("multi_head_attention_backward");
    const Matrix& X = cache.X;
    const std::size_t d_model = X.cols();
    if (num_heads == 0 || d_model % num_heads != 0 || cache.P.size() != num_heads) {
        throw std::invalid_argument(
            "multi_head_attention_backward: d_model " + std::to_string(d_model) +
            " must divide evenly by num_heads " + std::to_string(num_heads) + "."
        );
    }
    if (dy.rows() != X.rows() || dy.cols() != d_model) {
        throw std::invalid_argument(
            "multi_head_attention_backward: dy must be " + shape(X) +
            ", got " + shape(dy) + "."
        );
    }

    const Matrix& Q = cache.Q;
    const Matrix& K = cache.K;
    const Matrix& V = cache.V;
    const std::size_t d_head = d_model / num_heads;

    // out = joined Wo
    Matrix dWo = multiply(transpose(cache.joined), dy);
    Matrix djoined = multiply(dy, transpose(Wo));

    // Backward of concat is slicing; backward of slicing is concat.
    std::vector<Matrix> dQs, dKs, dVs;
    for (std::size_t h = 0; h < num_heads; h++) {
        std::size_t start = h * d_head;
        AttendGrads g = attend_backward(slice_cols(Q, start, d_head),
                                        slice_cols(K, start, d_head),
                                        slice_cols(V, start, d_head),
                                        cache.P[h],
                                        slice_cols(djoined, start, d_head));
        dQs.push_back(g.dQ);
        dKs.push_back(g.dK);
        dVs.push_back(g.dV);
    }
    Matrix dQ = concat_cols(dQs);
    Matrix dK = concat_cols(dKs);
    Matrix dV = concat_cols(dVs);

    Matrix dX = multiply(dQ, transpose(Wq)) +
                multiply(dK, transpose(Wk)) +
                multiply(dV, transpose(Wv));

    return {dX,
            multiply(transpose(X), dQ),
            multiply(transpose(X), dK),
            multiply(transpose(X), dV),
            dWo};
}

TransformerBlockGrads transformer_block_backward(const Matrix& x,
                                                 const TransformerBlock& block,
                                                 std::size_t num_heads,
                                                 const Matrix& dy) {
    return transformer_block_backward(transformer_block_forward(x, block, num_heads),
                                      block, num_heads, dy);
}

TransformerBlockGrads transformer_block_backward(const BlockCache& cache,
                                                 const TransformerBlock& block,
                                                 std::size_t num_heads,
                                                 const Matrix& dy) {
    PROF_SCOPE("transformer_block_backward");
    require_same_shape(cache.x, dy, "transformer_block_backward");

    // Activations saved by transformer_block_forward (see BlockCache).
    const Matrix& x = cache.x;
    const Matrix& h = cache.h;
    const Matrix& c = cache.c;
    const Matrix& f1 = cache.f1;
    const Matrix& g = cache.g;

    TransformerBlock grads(x.cols());

    // out = h + ffn: the shortcut passes dy straight to h,
    // and the feed-forward branch adds its own gradient on top.
    LinearGrads l2 = linear_backward(g, block.W2, dy);
    grads.W2 = l2.dweights;
    grads.b2 = l2.dbias;

    LinearGrads l1 = linear_backward(c, block.W1, gelu_backward(f1, l2.dinput));
    grads.W1 = l1.dweights;
    grads.b1 = l1.dbias;

    LayerNormGrads n2 = layer_norm_backward(h, block.ln2_gamma, l1.dinput);
    grads.ln2_gamma = n2.dgamma;
    grads.ln2_beta = n2.dbeta;
    Matrix dh = dy + n2.dx;

    // h = x + mha(a): same pattern again.
    MultiHeadGrads mh = multi_head_attention_backward(
        cache.attn, block.Wq, block.Wk, block.Wv, block.Wo, num_heads, dh);
    grads.Wq = mh.dWq;
    grads.Wk = mh.dWk;
    grads.Wv = mh.dWv;
    grads.Wo = mh.dWo;

    LayerNormGrads n1 = layer_norm_backward(x, block.ln1_gamma, mh.dX);
    grads.ln1_gamma = n1.dgamma;
    grads.ln1_beta = n1.dbeta;

    return {dh + n1.dx, grads};
}

GPT gpt_backward(const GPT& model, const std::vector<std::size_t>& ids,
                 const Matrix& dlogits) {
    // gpt_forward_cached checks the ids and sequence length.
    return gpt_backward(model, gpt_forward_cached(model, ids), dlogits);
}

GPT gpt_backward(const GPT& model, const GPTCache& cache, const Matrix& dlogits) {
    PROF_SCOPE("gpt_backward");
    const GPTConfig& cfg = model.config;
    const std::vector<std::size_t>& ids = cache.ids;
    if (cache.blocks.size() != model.blocks.size()) {
        throw std::invalid_argument("gpt_backward: cache doesn't match the model's layers.");
    }
    if (dlogits.rows() != ids.size() || dlogits.cols() != cfg.vocab_size) {
        throw std::invalid_argument(
            "gpt_backward: dlogits must be " + std::to_string(ids.size()) + "x" +
            std::to_string(cfg.vocab_size) + ", got " + shape(dlogits) + "."
        );
    }

    const Matrix& x = cache.x;
    const Matrix& xf = cache.xf;

    GPT grads(cfg);

    // logits = xf W_out
    MultiplyGrads out = multiply_backward(xf, model.W_out, dlogits);
    grads.W_out = out.dB;

    LayerNormGrads lnf = layer_norm_backward(x, model.lnf_gamma, out.dA);
    grads.lnf_gamma = lnf.dgamma;
    grads.lnf_beta = lnf.dbeta;
    Matrix dx = lnf.dx;

    // Blocks in reverse order, each passing its dx to the one before.
    for (std::size_t l = model.blocks.size(); l-- > 0;) {
        TransformerBlockGrads bg = transformer_block_backward(
            cache.blocks[l], model.blocks[l], cfg.num_heads, dx);
        grads.blocks[l] = bg.dblock;
        dx = bg.dx;
    }

    // x = embed(token_emb, ids) + first rows of pos_emb.
    // Positions past the sequence weren't used, so their gradient stays 0.
    grads.token_emb = embed_backward(dx, ids, cfg.vocab_size);
    grads.pos_emb = Matrix(cfg.max_seq_len, cfg.d_model);
    for (std::size_t i = 0; i < dx.rows(); i++) {
        for (std::size_t j = 0; j < dx.cols(); j++) {
            grads.pos_emb(i, j) = dx(i, j);
        }
    }

    return grads;
}

LossAndGrads gpt_loss_and_grads(const GPT& model,
                                const std::vector<std::size_t>& ids,
                                const std::vector<std::size_t>& targets) {
    // One forward pass; the backward pass reuses its saved activations.
    GPTCache cache = gpt_forward_cached(model, ids);
    double loss = cross_entropy(cache.logits, targets);
    return {loss, gpt_backward(model, cache, cross_entropy_backward(cache.logits, targets))};
}
