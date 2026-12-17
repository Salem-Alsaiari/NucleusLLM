// Times one training window and one Adam step at a chosen model size.
// Run with: make profile ARGS="[d_model] [layers] [seq_len] [heads] [vocab]"
// The table is single-threaded on purpose, so it shows the work itself; the
// last line times a whole 8-window batched step the way train runs it
// (with all threads, so the table also counts that step). Then the same
// 8-window step on the GPU (train --gpu), with every kernel's GPU time.
#include <chrono>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <random>
#include <string>
#include <vector>

#include "backward.h"
#include "gpu.h"
#include "model.h"
#include "optimizer.h"
#include "profile.h"

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

int main(int argc, char** argv) {
    auto arg = [&](int i, std::size_t fallback) {
        return argc > i ? static_cast<std::size_t>(std::stoul(argv[i])) : fallback;
    };
    GPTConfig cfg{arg(5, 2048), arg(1, 256), arg(4, 8), arg(2, 4), arg(3, 128)};
    std::printf("model: d_model %zu, layers %zu, seq_len %zu, heads %zu, vocab %zu\n\n",
                cfg.d_model, cfg.num_layers, cfg.max_seq_len, cfg.num_heads, cfg.vocab_size);

    std::mt19937 rng(1);
    GPT model = GPT::random(cfg, rng);
    Adam adam(cfg);

    // Random tokens: speed doesn't depend on what the text says.
    std::uniform_int_distribution<std::size_t> token(0, cfg.vocab_size - 1);
    std::vector<std::size_t> ids(cfg.max_seq_len), targets(cfg.max_seq_len);
    for (std::size_t& t : ids) t = token(rng);
    for (std::size_t& t : targets) t = token(rng);

    adam.step(model, gpt_loss_and_grads(model, ids, targets).grads);  // warm-up
#ifdef NUCLEUS_PROFILE
    prof_reset();
#endif

    const int reps = 5;
    double window = 0, step = 0;
    for (int r = 0; r < reps; r++) {
        Clock::time_point t = Clock::now();
        LossAndGrads lg = gpt_loss_and_grads(model, ids, targets);
        window += ms_since(t);
        t = Clock::now();
        adam.step(model, lg.grads);
        step += ms_since(t);
    }
    std::printf("training window (forward+backward): %8.2f ms\n", window / reps);
    std::printf("adam step:                          %8.2f ms\n\n", step / reps);
#ifdef NUCLEUS_PROFILE
    prof_report(reps);
#endif

    // A full step as train does it: 8 windows stacked into one batch.
    const std::size_t batch = 8;
    std::vector<std::size_t> bids, btargets;
    for (std::size_t b = 0; b < batch; b++) {
        bids.insert(bids.end(), ids.begin(), ids.end());
        btargets.insert(btargets.end(), targets.begin(), targets.end());
    }
    Clock::time_point t = Clock::now();
    for (int r = 0; r < reps; r++) {
        adam.step(model, gpt_loss_and_grads(model, bids, btargets, batch).grads);
    }
    std::printf("\nfull %zu-window batched step:         %8.2f ms\n", batch, ms_since(t) / reps);

    // The same step on the GPU.
    std::optional<GpuTrainer> gpu;
    try {
        gpu.emplace(model, adam, batch);
    } catch (const std::runtime_error& e) {
        std::printf("\nGPU skipped: %s\n", e.what());
        return 0;
    }
    gpu->step(bids, btargets, batch, 1e-3, 1.0);  // warm-up
#ifdef NUCLEUS_PROFILE
    prof_reset();
#endif
    t = Clock::now();
    for (int r = 0; r < reps; r++) gpu->step(bids, btargets, batch, 1e-3, 1.0);
    std::printf("full %zu-window step on the GPU (%s): %8.2f ms\n\n", batch,
                gpu->device_name().c_str(), ms_since(t) / reps);
#ifdef NUCLEUS_PROFILE
    prof_report(reps);
#endif
}
