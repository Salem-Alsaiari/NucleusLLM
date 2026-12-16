#include "test_util.h"

#include <iostream>
#include <random>
#include <set>
#include <vector>

#include "backward.h"
#include "optimizer.h"

int main() {
    std::mt19937 rng(99);
    GPTConfig cfg{5, 8, 2, 2, 6};

    // ---- parameters() ----
    GPT model = GPT::random(cfg, rng);
    std::vector<Matrix*> params = parameters(model);
    // token_emb, pos_emb, 12 per block, lnf_gamma, lnf_beta, W_out
    assert(params.size() == 2 + 12 * cfg.num_layers + 3);
    assert(std::set<Matrix*>(params.begin(), params.end()).size() == params.size());
    assert(params.front() == &model.token_emb && params.back() == &model.W_out);
    // Two models line up shape by shape
    GPT other(cfg);
    std::vector<const Matrix*> other_params = parameters(static_cast<const GPT&>(other));
    for (std::size_t k = 0; k < params.size(); k++)
        assert(params[k]->rows() == other_params[k]->rows() &&
               params[k]->cols() == other_params[k]->cols());

    // ---- first step: each weight moves by about lr against its gradient ----
    // With zero-started state and bias correction, m_hat = g and v_hat = g^2,
    // so the step is lr * g / (|g| + eps), i.e. ~lr in the direction of -g.
    std::vector<std::size_t> ids = {0, 1, 2, 3, 4};
    std::vector<std::size_t> targets = {1, 2, 3, 4, 0};
    GPT before = model;
    GPT grads = gpt_loss_and_grads(model, ids, targets).grads;
    Adam adam(cfg, 0.01);
    adam.step(model, grads);
    assert(adam.steps() == 1);
    std::vector<const Matrix*> pb = parameters(static_cast<const GPT&>(before));
    std::vector<const Matrix*> pg = parameters(static_cast<const GPT&>(grads));
    for (std::size_t k = 0; k < params.size(); k++)
        for (std::size_t i = 0; i < params[k]->rows(); i++)
            for (std::size_t j = 0; j < params[k]->cols(); j++) {
                double g = (*pg[k])(i, j);
                double expected = (*pb[k])(i, j) - 0.01 * g / (std::abs(g) + 1e-8);
                assert(near((*params[k])(i, j), expected));
            }

    // A zero gradient on the very first step leaves weights unchanged
    GPT still = GPT::random(cfg, rng);
    GPT still_before = still;
    GPT zero_grads(cfg);
    for (Matrix* p : parameters(zero_grads)) *p = Matrix(p->rows(), p->cols());
    Adam adam2(cfg);
    adam2.step(still, zero_grads);
    assert(near(still.W_out, still_before.W_out) && near(still.token_emb, still_before.token_emb));

    // ---- it learns: memorize one short sequence ----
    GPT learner = GPT::random(cfg, rng);
    Adam opt(cfg, 0.01);
    double first_loss = gpt_loss_and_grads(learner, ids, targets).loss;
    double last_loss = first_loss;
    for (int step = 0; step < 200; step++) {
        LossAndGrads lg = gpt_loss_and_grads(learner, ids, targets);
        last_loss = lg.loss;
        opt.step(learner, lg.grads);
    }
    assert(first_loss > 1.4);      // ~log(5) = 1.61 when guessing
    assert(last_loss < 0.05);      // has memorized the sequence

    // ---- errors ----
    assert(throws([&] { Adam(cfg, 0.0); }));
    assert(throws([&] { Adam(cfg, 0.01, 1.0); }));
    GPT wrong(GPTConfig{5, 8, 2, 1, 6});
    assert(throws([&] { opt.step(wrong, grads); }));
    assert(throws([&] { opt.set_learning_rate(-1); }));
    opt.set_learning_rate(0.005);
    assert(opt.learning_rate() == 0.005);

    // ---- lr_schedule ----
    // 10 warmup steps up to 1.0, then cosine down to 0.1 at step 110.
    assert(near(lr_schedule(1, 110, 1.0, 10), 0.1));
    assert(near(lr_schedule(5, 110, 1.0, 10), 0.5));
    assert(near(lr_schedule(10, 110, 1.0, 10), 1.0));    // peak
    assert(near(lr_schedule(60, 110, 1.0, 10), 0.55));   // halfway: (1 + 0.1) / 2
    assert(near(lr_schedule(110, 110, 1.0, 10), 0.1));   // last step: min_ratio
    for (std::size_t s = 11; s < 110; s++) {             // decay never goes up
        assert(lr_schedule(s + 1, 110, 1.0, 10) <= lr_schedule(s, 110, 1.0, 10));
    }
    assert(near(lr_schedule(3, 3, 1.0, 100), 1.0));      // warmup capped at the run
    assert(throws([] { lr_schedule(0, 10, 1.0, 2); }));
    assert(throws([] { lr_schedule(11, 10, 1.0, 2); }));

    // ---- clip_grad_norm ----
    {
        GPTConfig small{3, 2, 1, 1, 2};
        GPT g(small);
        for (Matrix* p : parameters(g)) *p = Matrix(p->rows(), p->cols());
        g.W_out(0, 0) = 3.0;
        g.token_emb(1, 1) = 4.0;                         // overall norm 5
        GPT kept = g;
        assert(near(clip_grad_norm(kept, 10.0), 5.0));   // under the limit: unchanged
        assert(kept.W_out(0, 0) == 3.0f && kept.token_emb(1, 1) == 4.0f);
        assert(near(clip_grad_norm(g, 1.0), 5.0));       // over: scaled to norm 1
        assert(near(g.W_out(0, 0), 0.6) && near(g.token_emb(1, 1), 0.8));
        assert(throws([&] { clip_grad_norm(g, 0.0); }));
    }

    std::cout << "All optimizer tests passed (loss " << first_loss
              << " -> " << last_loss << ").\n";
    return 0;
}
