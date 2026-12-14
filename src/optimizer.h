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
    void set_learning_rate(double lr);
};

#endif
