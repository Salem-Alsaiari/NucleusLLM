#ifndef GPU_H
#define GPU_H

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "model.h"
#include "optimizer.h"

// Trains a GPT on the GPU through OpenCL (any vendor; here the Ryzen's
// integrated Radeon). The weights, gradients, Adam state and every
// activation stay in GPU memory; each step only sends the token ids in and
// reads the loss and gradient norm back.
//
// It does the same math as the CPU path (gpt_loss_and_grads, clip_grad_norm,
// Adam::step) but adds things up in a different order, so results match to
// about 5 digits, not bit for bit.
class GpuTrainer {
public:
    // Copies model and adam's state to the GPU. max_windows is the most
    // windows (of max_seq_len tokens) a step will get; loss() splits bigger
    // batches. Throws if there's no usable OpenCL GPU.
    GpuTrainer(const GPT& model, const Adam& adam, std::size_t max_windows);
    ~GpuTrainer();

    struct StepResult {
        double loss;       // mean cross-entropy before the update
        double grad_norm;  // before clipping, as clip_grad_norm returns
    };

    // One training step: forward, backward, clip the gradient norm to
    // max_norm, then Adam with learning rate lr. ids and targets hold
    // num_windows windows of max_seq_len tokens each.
    StepResult step(const std::vector<std::size_t>& ids,
                    const std::vector<std::size_t>& targets,
                    std::size_t num_windows, double lr, double max_norm);

    // Mean cross-entropy without training (any number of windows).
    double loss(const std::vector<std::size_t>& ids,
                const std::vector<std::size_t>& targets, std::size_t num_windows);

    // Copies the weights and Adam's state (including its step count) back,
    // e.g. to save them. model and adam must have this trainer's config.
    void download(GPT& model, Adam& adam) const;

    // The GPU's name, for the log.
    std::string device_name() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif
