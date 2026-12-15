#include <chrono>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "backward.h"
#include "checkpoint.h"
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
const char* DEFAULT_MODEL = "models/model.bin";
const std::size_t MAX_MESSAGE_CHARS = 100;  // safety limit per message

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

// tinyllm train [text file] [steps] [model file]
static void train(const std::string& path, std::size_t steps,
                  const std::string& model_path) {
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

        // Draw windows first, on this thread: rng isn't thread-safe, and the
        // same draw order keeps runs identical to the single-threaded version.
        std::vector<Window> windows;
        for (std::size_t b = 0; b < BATCH_SIZE; b++) {
            windows.push_back(random_window(data.train, SEQ_LEN, rng));
        }

        // OpenMP spreads the windows over a reused pool of threads. They only
        // read the model, and each writes its own slot, so no locks needed.
        // (Built without -fopenmp, the pragma is ignored and this runs serially.)
        std::vector<std::optional<LossAndGrads>> results(windows.size());
        #pragma omp parallel for
        for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(windows.size()); b++) {
            results[b] = gpt_loss_and_grads(model, windows[b].ids, windows[b].targets);
        }

        // Sum in a fixed order so the result doesn't depend on thread timing.
        for (const std::optional<LossAndGrads>& lg : results) {
            std::vector<const Matrix*> g = parameters(static_cast<const GPT&>(lg->grads));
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

    save_checkpoint(model_path, model, data.tokenizer);
    std::cout << "\nSaved model to " << model_path << "\n";
}

// tinyllm generate [model file] [count] [temperature] [prompt]
// Writes count separate messages (names). Each starts on a fresh line with
// the prompt, and ends when the model itself writes a newline.
static void generate_text(const std::string& model_path, std::size_t count,
                          double temperature, const std::string& prompt_text) {
    Checkpoint cp = load_checkpoint(model_path);

    // A new seed each run, so each run gives different text.
    std::random_device seed_source;
    std::mt19937 rng(seed_source());

    const std::string& vocab = cp.tokenizer.vocabulary();
    if (vocab.find('\n') == std::string::npos) {
        throw std::runtime_error(
            "this model never saw a newline, so it can't mark where a message ends."
        );
    }
    std::size_t newline = cp.tokenizer.encode("\n")[0];

    // Leading newline: tells the model a new message is starting.
    std::vector<std::size_t> prompt = cp.tokenizer.encode("\n" + prompt_text);

    for (std::size_t i = 0; i < count; i++) {
        std::vector<std::size_t> out = generate(cp.model, prompt, MAX_MESSAGE_CHARS,
                                                rng, temperature, newline);
        std::string text = cp.tokenizer.decode(out).substr(1);  // drop leading newline
        if (!text.empty() && text.back() == '\n') {
            text.pop_back();
        } else {
            text += "...";  // hit the length limit before the model ended it
        }
        std::cout << text << "\n";
    }
}

static void print_usage() {
    std::cout << "Usage:\n"
              << "  tinyllm train [text file] [steps] [model file]\n"
              << "      defaults: data/names.txt 2000 " << DEFAULT_MODEL << "\n"
              << "  tinyllm generate [model file] [count] [temperature] [prompt]\n"
              << "      defaults: " << DEFAULT_MODEL << " 10 0.8 (no prompt)\n";
}

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    auto arg = [&](std::size_t i, const std::string& fallback) {
        return i < args.size() ? args[i] : fallback;
    };

    try {
        if (args.empty()) {
            print_usage();  // asking for help isn't an error
            return EXIT_SUCCESS;
        }

        if (args[0] == "train") {
            train(arg(1, "data/names.txt"), std::stoul(arg(2, "2000")),
                  arg(3, DEFAULT_MODEL));
        } else if (args[0] == "generate") {
            generate_text(arg(1, DEFAULT_MODEL), std::stoul(arg(2, "10")),
                          std::stod(arg(3, "0.8")), arg(4, ""));
        } else {
            std::cerr << "Unknown command '" << args[0] << "'.\n";
            print_usage();
            return EXIT_FAILURE;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
