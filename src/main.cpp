#include <chrono>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "backward.h"
#include "data.h"
#include "model.h"
#include "optimizer.h"

// Training settings. Small on purpose: names are short and the code is slow.
const std::size_t D_MODEL = 32;
const std::size_t NUM_HEADS = 4;
const std::size_t NUM_LAYERS = 2;
const std::size_t SEQ_LEN = 16;       // context length (a few names)
const std::size_t BATCH_SIZE = 8;     // windows averaged per step
const double LEARNING_RATE = 3e-3;
const std::size_t EVAL_EVERY = 100;   // steps between progress reports
const std::size_t EVAL_WINDOWS = 32;  // windows averaged for each reported loss
const unsigned SEED = 1337;

// Average loss over random windows, without training.
static double estimate_loss(const GPT& model, const std::vector<std::size_t>& data,
                            std::mt19937& rng) {
    double total = 0.0;
    for (std::size_t k = 0; k < EVAL_WINDOWS; k++) {
        Window w = random_window(data, SEQ_LEN, rng);
        total += cross_entropy(gpt_forward(model, w.ids), w.targets);
    }
    return total / static_cast<double>(EVAL_WINDOWS);
}

int main(int argc, char** argv) {
    try {
        // Usage: tinyllm [text file] [steps]
        std::string path = argc > 1 ? argv[1] : "data/names.txt";
        std::size_t steps = argc > 2 ? std::stoul(argv[2]) : 2000;

        Dataset data = make_dataset(load_text(path));
        std::cout << "Loaded " << path << ": vocab " << data.tokenizer.vocab_size()
                  << ", " << data.train.size() << " train / " << data.val.size()
                  << " held-out characters\n";

        GPTConfig config{data.tokenizer.vocab_size(), D_MODEL, NUM_HEADS,
                         NUM_LAYERS, SEQ_LEN};
        std::mt19937 rng(SEED);
        GPT model = GPT::random(config, rng);
        Adam adam(config, LEARNING_RATE);

        std::size_t num_params = 0;
        for (const Matrix* p : parameters(static_cast<const GPT&>(model))) {
            num_params += p->rows() * p->cols();
        }
        std::cout << "Model: " << num_params << " weights, " << steps << " steps of "
                  << BATCH_SIZE << " x " << SEQ_LEN << " characters\n\n";

        auto start = std::chrono::steady_clock::now();

        for (std::size_t step = 1; step <= steps; step++) {
            // Average the gradients of several windows for a steadier step.
            GPT grads(config);
            std::vector<Matrix*> sum = parameters(grads);
            for (Matrix* p : sum) *p = Matrix(p->rows(), p->cols());

            for (std::size_t b = 0; b < BATCH_SIZE; b++) {
                Window w = random_window(data.train, SEQ_LEN, rng);
                LossAndGrads lg = gpt_loss_and_grads(model, w.ids, w.targets);
                std::vector<const Matrix*> g = parameters(static_cast<const GPT&>(lg.grads));
                for (std::size_t k = 0; k < sum.size(); k++) *sum[k] += *g[k];
            }
            for (Matrix* p : sum) *p = scale(*p, 1.0 / static_cast<double>(BATCH_SIZE));

            adam.step(model, grads);

            if (step % EVAL_EVERY == 0 || step == 1 || step == steps) {
                double seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start).count();
                std::cout << "step " << step
                          << "  train loss " << estimate_loss(model, data.train, rng)
                          << "  held-out loss " << estimate_loss(model, data.val, rng)
                          << "  (" << seconds << " s)\n";
            }
        }

        // Sample: start after a newline, so it begins a fresh name.
        std::vector<std::size_t> prompt = data.tokenizer.encode("\n");
        std::vector<std::size_t> out = generate(model, prompt, 200, rng, 0.8);
        std::cout << "\nSample names:" << data.tokenizer.decode(out) << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
