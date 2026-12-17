#include "test_util.h"

#include <iostream>
#include <optional>
#include <random>
#include <vector>

#include "backward.h"
#include "gpu.h"
#include "model.h"
#include "optimizer.h"

// Largest |a - b| over all weights, and largest |b| (to judge it against).
static void compare(const GPT& a, const GPT& b, double& diff, double& size) {
    diff = 0.0;
    size = 0.0;
    std::vector<const Matrix*> pa = parameters(a), pb = parameters(b);
    for (std::size_t k = 0; k < pa.size(); k++) {
        const std::size_t n = pa[k]->rows() * pa[k]->cols();
        for (std::size_t e = 0; e < n; e++) {
            diff = std::max(diff, std::abs(double(pa[k]->data()[e]) - pb[k]->data()[e]));
            size = std::max(size, std::abs(double(pb[k]->data()[e])));
        }
    }
}

int main() {
    // T = 70 and d_head = 8 aren't multiples of the GPU's 64 x 64 tiles, so
    // every kernel's edge handling runs.
    const GPTConfig cfg{50, 32, 4, 2, 70};
    const std::size_t W = 3, T = cfg.max_seq_len;
    std::mt19937 rng(7);
    GPT model = GPT::random(cfg, rng, 0.1);
    Adam adam(cfg, 1e-2);

    std::uniform_int_distribution<std::size_t> token(0, cfg.vocab_size - 1);
    auto random_ids = [&](std::size_t n) {
        std::vector<std::size_t> v(n);
        for (std::size_t& x : v) x = token(rng);
        return v;
    };
    const std::vector<std::size_t> ids = random_ids(W * T), targets = random_ids(W * T);

    std::optional<GpuTrainer> gpu;
    try {
        gpu.emplace(model, adam, W);
    } catch (const std::runtime_error& e) {
        std::cout << "GPU tests skipped: " << e.what() << "\n";
        return 0;
    }

    // ---- Loss matches the CPU, also when split into chunks ----
    const double cpu_loss = cross_entropy(gpt_forward_cached(model, ids, W).logits, targets);
    assert(near(gpu->loss(ids, targets, W), cpu_loss, 1e-5));
    const std::vector<std::size_t> ids5 = random_ids(5 * T), targets5 = random_ids(5 * T);
    assert(near(gpu->loss(ids5, targets5, 5),
                cross_entropy(gpt_forward_cached(model, ids5, 5).logits, targets5), 1e-5));
    assert(throws([&] { gpu->step(ids5, targets5, 5, 1e-2, 1.0); }));  // more than max_windows

    // ---- Two training steps match the CPU's ----
    for (int s = 0; s < 2; s++) {
        LossAndGrads lg = gpt_loss_and_grads(model, ids, targets, W);
        const double norm = clip_grad_norm(lg.grads, 0.5);  // clips: norm is bigger
        adam.set_learning_rate(1e-2);
        adam.step(model, lg.grads);

        const GpuTrainer::StepResult r = gpu->step(ids, targets, W, 1e-2, 0.5);
        assert(near(r.loss, lg.loss, 1e-5));
        assert(near(r.grad_norm, norm, 1e-4));
        assert(norm > 0.5);
    }

    GPT gpu_model(cfg);
    Adam gpu_adam(cfg, 1e-2);
    gpu->download(gpu_model, gpu_adam);
    assert(gpu_adam.steps() == 2);

    // Adam's m and v are running averages of the (clipped) gradients, so
    // they check every gradient. Float sums in another order: ~1e-6 apart.
    double diff, size;
    compare(gpu_adam.first_moments(), adam.first_moments(), diff, size);
    assert(diff <= 1e-3 * size);
    compare(gpu_adam.second_moments(), adam.second_moments(), diff, size);
    assert(diff <= 1e-3 * size);

    // Weights: Adam's first steps move each weight by about lr * sign(g),
    // so a gradient that's ~0 could flip sign between CPU and GPU; compare
    // only weights whose gradient clearly isn't ~0.
    std::vector<const Matrix*> pw = parameters(static_cast<const GPT&>(gpu_model));
    std::vector<const Matrix*> cw = parameters(static_cast<const GPT&>(model));
    std::vector<const Matrix*> cm = parameters(static_cast<const GPT&>(adam.first_moments()));
    compare(gpu_adam.first_moments(), adam.first_moments(), diff, size);
    std::size_t checked = 0;
    for (std::size_t k = 0; k < pw.size(); k++) {
        for (std::size_t e = 0; e < pw[k]->rows() * pw[k]->cols(); e++) {
            if (std::abs(cm[k]->data()[e]) < 1e-2 * size) continue;
            assert(near(pw[k]->data()[e], cw[k]->data()[e], 1e-4));
            checked++;
        }
    }
    assert(checked > 1000);

    std::cout << "All GPU tests passed (" << gpu->device_name() << ").\n";
    return 0;
}
