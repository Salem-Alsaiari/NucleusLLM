#include "model.h"
#include "profile.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Causal attention on already-projected Q, K, V (one head).
Matrix attention_weights(const Matrix& Q, const Matrix& K) {
    // Dividing by sqrt(d_head) keeps scores from growing with the head size,
    // which would make softmax put nearly all weight on one token.
    double d_head = static_cast<double>(Q.cols());
    Matrix scores = scale(multiply_bt(Q, K), 1.0 / std::sqrt(d_head));

    return softmax_rows(causal_mask(scores));
}

static Matrix attend(const Matrix& Q, const Matrix& K, const Matrix& V) {
    return multiply(attention_weights(Q, K), V);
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
    return multi_head_attention_forward(X, Wq, Wk, Wv, Wo, num_heads).out;
}

AttentionCache multi_head_attention_forward(const Matrix& X, const Matrix& Wq,
                                            const Matrix& Wk, const Matrix& Wv,
                                            const Matrix& Wo, std::size_t num_heads,
                                            std::size_t num_windows) {
    PROF_SCOPE("multi_head_attention");
    const std::size_t d_model = X.cols();

    if (num_heads == 0 || d_model % num_heads != 0) {
        throw std::invalid_argument(
            "multi_head_attention: d_model " + std::to_string(d_model) +
            " must divide evenly by num_heads " + std::to_string(num_heads) + "."
        );
    }
    if (num_windows == 0 || X.rows() % num_windows != 0) {
        throw std::invalid_argument(
            "multi_head_attention: " + std::to_string(X.rows()) +
            " rows don't split into " + std::to_string(num_windows) + " equal windows."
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
    const std::size_t T = X.rows() / num_windows;
    const std::ptrdiff_t tasks = static_cast<std::ptrdiff_t>(num_windows * num_heads);
    std::vector<std::optional<Matrix>> P(tasks);  // Matrix has no empty state
    Matrix joined(X.rows(), d_model);

    // Every (window, head) pair is independent and writes its own block of
    // joined, so they can run on different threads without locks.
    #pragma omp parallel for schedule(dynamic)
    for (std::ptrdiff_t t = 0; t < tasks; t++) {
        const std::size_t row = (t / num_heads) * T;
        const std::size_t col = (t % num_heads) * d_head;
        P[t] = attention_weights(slice_block(Q, row, T, col, d_head),
                                 slice_block(K, row, T, col, d_head));
        paste_block(joined, multiply(*P[t], slice_block(V, row, T, col, d_head)), row, col);
    }

    std::vector<Matrix> Ps;
    Ps.reserve(P.size());
    for (std::optional<Matrix>& p : P) Ps.push_back(std::move(*p));

    Matrix out = multiply(joined, Wo);
    return {num_windows, X, std::move(Q), std::move(K), std::move(V),
            std::move(Ps), std::move(joined), std::move(out)};
}

TransformerBlock::TransformerBlock(std::size_t d_model)
    : ln1_gamma(1, d_model, 1.0), ln1_beta(1, d_model),
      Wq(d_model, d_model), Wk(d_model, d_model),
      Wv(d_model, d_model), Wo(d_model, d_model),
      ln2_gamma(1, d_model, 1.0), ln2_beta(1, d_model),
      W1(d_model, 4 * d_model), b1(1, 4 * d_model),
      W2(4 * d_model, d_model), b2(1, d_model) {}

TransformerBlock TransformerBlock::random(std::size_t d_model,
                                          std::mt19937& rng, double stddev) {
    TransformerBlock block(d_model);
    block.Wq = Matrix::random(d_model, d_model, rng, stddev);
    block.Wk = Matrix::random(d_model, d_model, rng, stddev);
    block.Wv = Matrix::random(d_model, d_model, rng, stddev);
    block.Wo = Matrix::random(d_model, d_model, rng, stddev);
    block.W1 = Matrix::random(d_model, 4 * d_model, rng, stddev);
    block.W2 = Matrix::random(4 * d_model, d_model, rng, stddev);
    return block;
}

std::size_t TransformerBlock::d_model() const {
    return Wq.rows();
}

Matrix feed_forward(const Matrix& x, const Matrix& W1, const Matrix& b1,
                    const Matrix& W2, const Matrix& b2) {
    PROF_SCOPE("feed_forward");
    return linear(gelu(linear(x, W1, b1)), W2, b2);
}

Matrix transformer_block(const Matrix& x, const TransformerBlock& block,
                         std::size_t num_heads) {
    return transformer_block_forward(x, block, num_heads).out;
}

BlockCache transformer_block_forward(const Matrix& x, const TransformerBlock& block,
                                     std::size_t num_heads, std::size_t num_windows) {
    PROF_SCOPE("transformer_block");
    if (x.cols() != block.d_model()) {
        throw std::invalid_argument(
            "transformer_block: input has " + std::to_string(x.cols()) +
            " columns but the block expects d_model " +
            std::to_string(block.d_model()) + "."
        );
    }

    AttentionCache attn = multi_head_attention_forward(
        layer_norm(x, block.ln1_gamma, block.ln1_beta),
        block.Wq, block.Wk, block.Wv, block.Wo, num_heads, num_windows);
    Matrix h = x + attn.out;

    // Same as feed_forward, keeping the intermediates.
    Matrix c = layer_norm(h, block.ln2_gamma, block.ln2_beta);
    Matrix f1 = linear(c, block.W1, block.b1);
    Matrix g = gelu(f1);
    Matrix out = h + linear(g, block.W2, block.b2);

    return {x, std::move(attn), std::move(h), std::move(c),
            std::move(f1), std::move(g), std::move(out)};
}

static const GPTConfig& validated(const GPTConfig& config) {
    if (config.vocab_size == 0 || config.d_model == 0 ||
        config.num_heads == 0 || config.num_layers == 0 ||
        config.max_seq_len == 0) {
        throw std::invalid_argument("GPTConfig: every size must be positive.");
    }
    if (config.d_model % config.num_heads != 0) {
        throw std::invalid_argument(
            "GPTConfig: d_model " + std::to_string(config.d_model) +
            " must divide evenly by num_heads " +
            std::to_string(config.num_heads) + "."
        );
    }
    return config;
}

GPT::GPT(const GPTConfig& cfg)
    : config(validated(cfg)),
      token_emb(cfg.vocab_size, cfg.d_model),
      pos_emb(cfg.max_seq_len, cfg.d_model),
      blocks(cfg.num_layers, TransformerBlock(cfg.d_model)),
      lnf_gamma(1, cfg.d_model, 1.0), lnf_beta(1, cfg.d_model),
      W_out(cfg.d_model, cfg.vocab_size) {}

GPT GPT::random(const GPTConfig& config, std::mt19937& rng, double stddev) {
    GPT model(config);
    model.token_emb = Matrix::random(config.vocab_size, config.d_model, rng, stddev);
    model.pos_emb = Matrix::random(config.max_seq_len, config.d_model, rng, stddev);
    for (TransformerBlock& block : model.blocks) {
        block = TransformerBlock::random(config.d_model, rng, stddev);
    }
    model.W_out = Matrix::random(config.d_model, config.vocab_size, rng, stddev);
    return model;
}

Matrix gpt_forward(const GPT& model, const std::vector<std::size_t>& ids) {
    return gpt_forward_cached(model, ids).logits;
}

GPTCache gpt_forward_cached(const GPT& model, const std::vector<std::size_t>& ids,
                            std::size_t num_windows) {
    PROF_SCOPE("gpt_forward");
    if (num_windows == 0 || ids.size() % num_windows != 0) {
        throw std::invalid_argument(
            "gpt_forward: " + std::to_string(ids.size()) + " tokens don't split into " +
            std::to_string(num_windows) + " equal windows."
        );
    }
    const std::size_t T = ids.size() / num_windows;
    if (T == 0 || T > model.config.max_seq_len) {
        throw std::invalid_argument(
            "gpt_forward: need 1.." + std::to_string(model.config.max_seq_len) +
            " tokens per window, got " + std::to_string(T) + "."
        );
    }

    // embed() rejects ids outside the vocabulary. Each window starts again
    // at position 0.
    Matrix x = embed(model.token_emb, ids);
    for (std::size_t i = 0; i < x.rows(); i++) {
        for (std::size_t j = 0; j < x.cols(); j++) x(i, j) += model.pos_emb(i % T, j);
    }

    std::vector<BlockCache> blocks;
    blocks.reserve(model.blocks.size());
    for (const TransformerBlock& block : model.blocks) {
        blocks.push_back(transformer_block_forward(x, block, model.config.num_heads,
                                                   num_windows));
        x = blocks.back().out;
    }

    Matrix xf = layer_norm(x, model.lnf_gamma, model.lnf_beta);
    Matrix logits = multiply(xf, model.W_out);
    return {ids, num_windows, std::move(blocks), std::move(x), std::move(xf),
            std::move(logits)};
}

std::vector<Matrix*> parameters(GPT& model) {
    std::vector<Matrix*> params = {&model.token_emb, &model.pos_emb};

    for (TransformerBlock& b : model.blocks) {
        for (Matrix* m : {&b.ln1_gamma, &b.ln1_beta, &b.Wq, &b.Wk, &b.Wv, &b.Wo,
                          &b.ln2_gamma, &b.ln2_beta, &b.W1, &b.b1, &b.W2, &b.b2}) {
            params.push_back(m);
        }
    }

    params.push_back(&model.lnf_gamma);
    params.push_back(&model.lnf_beta);
    params.push_back(&model.W_out);
    return params;
}

std::vector<const Matrix*> parameters(const GPT& model) {
    // Same list; the const_cast is safe because we only hand out const pointers.
    std::vector<Matrix*> params = parameters(const_cast<GPT&>(model));
    return std::vector<const Matrix*>(params.begin(), params.end());
}

std::vector<std::size_t> generate(const GPT& model, std::vector<std::size_t> prompt,
                                  std::size_t num_tokens, std::mt19937& rng,
                                  double temperature,
                                  std::optional<std::size_t> stop_token) {
    if (prompt.empty()) {
        throw std::invalid_argument("generate: prompt must have at least one token.");
    }
    if (temperature < 0.0) {
        throw std::invalid_argument("generate: temperature can't be negative.");
    }

    const std::size_t max_len = model.config.max_seq_len;

    for (std::size_t step = 0; step < num_tokens; step++) {
        std::size_t start = prompt.size() > max_len ? prompt.size() - max_len : 0;
        std::vector<std::size_t> context(prompt.begin() + start, prompt.end());

        Matrix logits = gpt_forward(model, context);
        std::size_t last = logits.rows() - 1;
        std::size_t vocab = logits.cols();

        std::size_t next = 0;
        if (temperature == 0.0) {
            for (std::size_t j = 1; j < vocab; j++) {
                if (logits(last, j) > logits(last, next)) next = j;
            }
        } else {
            Matrix scaled(1, vocab);
            for (std::size_t j = 0; j < vocab; j++) {
                scaled(0, j) = logits(last, j) / temperature;
            }
            Matrix probs = softmax_rows(scaled);
            std::vector<double> weights(vocab);
            for (std::size_t j = 0; j < vocab; j++) weights[j] = probs(0, j);
            std::discrete_distribution<std::size_t> pick(weights.begin(), weights.end());
            next = pick(rng);
        }

        prompt.push_back(next);
        if (stop_token && next == *stop_token) break;
    }

    return prompt;
}
