#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include <cstddef>

#include "model.h"

// Adam optimizer. Keeps, for every weight, a running average of its
// gradient (m) and of its squared gradient (v), and moves each weight by
//   lr * m_hat / (sqrt(v_hat) + eps)
// where m_hat, v_hat correct for m and v starting at zero.
class Adam {
private:
    double lr_, beta1_, beta2_, eps_;
    std::size_t steps_ = 0;
    GPT m_;  // same shapes as the model, all zero to start
    GPT v_;

public:
    explicit Adam(const GPTConfig& config, double lr = 1e-3,
                  double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8);

    // Updates every weight of model using grads (from gpt_loss_and_grads).
    // Throws if the model or grads don't match the config Adam was made with.
    void step(GPT& model, const GPT& grads);

    std::size_t steps() const;
    double learning_rate() const;
    double beta1() const { return beta1_; }
    double beta2() const { return beta2_; }
    double eps() const { return eps_; }
    void set_learning_rate(double lr);

    // The running averages and step count, for saving and resuming training
    // (see save_train_state). They have the model's shapes.
    const GPT& first_moments() const { return m_; }
    const GPT& second_moments() const { return v_; }
    GPT& first_moments() { return m_; }
    GPT& second_moments() { return v_; }
    void set_steps(std::size_t steps) { steps_ = steps; }
};

// Learning rate for step (1-based) of total_steps, the schedule GPT-style
// models train with:
//   warmup: rises linearly from max_lr / warmup_steps to max_lr over the
//           first warmup_steps steps, so the big, random early gradients of
//           a fresh model can't throw it far off course;
//   decay:  then follows half a cosine wave down to min_ratio * max_lr at
//           the last step, so late steps make small, fine adjustments
//           instead of bouncing around the minimum.
double lr_schedule(std::size_t step, std::size_t total_steps, double max_lr,
                   std::size_t warmup_steps, double min_ratio = 0.1);

// If the gradient's overall size (the square root of the sum of every
// squared entry, over all weights) is above max_norm, scales every gradient
// down so it is exactly max_norm. The direction stays the same; only a rare
// huge step is shortened. Returns the size before clipping.
double clip_grad_norm(GPT& grads, double max_norm);

#endif
