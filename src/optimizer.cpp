#include "optimizer.h"

#include <cmath>
#include <stdexcept>
#include <vector>

static GPT zeros_like(const GPTConfig& config) {
    GPT model(config);
    // GPT(config) starts layer-norm gammas at 1; optimizer state must be all 0.
    for (Matrix* p : parameters(model)) {
        *p = Matrix(p->rows(), p->cols());
    }
    return model;
}

static bool same_config(const GPTConfig& a, const GPTConfig& b) {
    return a.vocab_size == b.vocab_size && a.d_model == b.d_model &&
           a.num_heads == b.num_heads && a.num_layers == b.num_layers &&
           a.max_seq_len == b.max_seq_len;
}

Adam::Adam(const GPTConfig& config, double lr, double beta1, double beta2, double eps)
    : lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps),
      m_(zeros_like(config)), v_(zeros_like(config)) {
    if (lr <= 0 || beta1 < 0 || beta1 >= 1 || beta2 < 0 || beta2 >= 1 || eps <= 0) {
        throw std::invalid_argument(
            "Adam: need lr > 0, 0 <= beta1, beta2 < 1 and eps > 0."
        );
    }
}

void Adam::step(GPT& model, const GPT& grads) {
    if (!same_config(model.config, m_.config) || !same_config(grads.config, m_.config)) {
        throw std::invalid_argument(
            "Adam::step: model and grads must have the config Adam was made with."
        );
    }

    steps_++;
    const double t = static_cast<double>(steps_);
    const double correct1 = 1.0 - std::pow(beta1_, t);
    const double correct2 = 1.0 - std::pow(beta2_, t);

    std::vector<Matrix*> params = parameters(model);
    std::vector<const Matrix*> gs = parameters(grads);
    std::vector<Matrix*> ms = parameters(m_);
    std::vector<Matrix*> vs = parameters(v_);

    for (std::size_t k = 0; k < params.size(); k++) {
        Matrix& p = *params[k];
        const Matrix& g = *gs[k];
        Matrix& m = *ms[k];
        Matrix& v = *vs[k];

        if (g.rows() != p.rows() || g.cols() != p.cols()) {
            throw std::invalid_argument(
                "Adam::step: a gradient's shape doesn't match its weight."
            );
        }

        for (std::size_t i = 0; i < p.rows(); i++) {
            for (std::size_t j = 0; j < p.cols(); j++) {
                double gij = g(i, j);
                m(i, j) = beta1_ * m(i, j) + (1.0 - beta1_) * gij;
                v(i, j) = beta2_ * v(i, j) + (1.0 - beta2_) * gij * gij;

                double m_hat = m(i, j) / correct1;
                double v_hat = v(i, j) / correct2;
                p(i, j) -= lr_ * m_hat / (std::sqrt(v_hat) + eps_);
            }
        }
    }
}

std::size_t Adam::steps() const {
    return steps_;
}

double Adam::learning_rate() const {
    return lr_;
}

void Adam::set_learning_rate(double lr) {
    if (lr <= 0) {
        throw std::invalid_argument("Adam: learning rate must be positive.");
    }
    lr_ = lr;
}
