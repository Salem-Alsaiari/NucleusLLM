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

// Settings the train command can change with --options. The defaults are a
// tiny model, enough for names; stories want e.g.
//   --d-model 256 --layers 4 --heads 8 --seq-len 128
struct TrainOptions {
    std::size_t d_model = 32;
    std::size_t num_heads = 4;      // must divide d_model
    std::size_t num_layers = 2;
    std::size_t seq_len = 16;       // context length in characters
    std::size_t batch_size = 8;     // windows averaged per step
    double learning_rate = 3e-3;
};

const std::size_t EVAL_EVERY = 100;   // steps between progress reports
const std::size_t EVAL_WINDOWS = 32;  // windows averaged for each reported loss
const unsigned SEED = 1337;
const char* DEFAULT_MODEL = "models/model.bin";
const std::size_t MAX_MESSAGE_CHARS = 100;  // safety limit per message

// Average loss over random windows, without training.
static double estimate_loss(const GPT& model, const std::vector<std::size_t>& data,
                            std::mt19937& rng) {
    const std::size_t seq_len = model.config.max_seq_len;

    // Same pattern as the training batch: draw on this thread, run the
    // windows in parallel, add up in a fixed order.
    std::vector<Window> windows;
    for (std::size_t k = 0; k < EVAL_WINDOWS; k++) {
        windows.push_back(random_window(data, seq_len, rng));
    }
    std::vector<double> losses(windows.size());
    #pragma omp parallel for
    for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(windows.size()); k++) {
        losses[k] = cross_entropy(gpt_forward(model, windows[k].ids), windows[k].targets);
    }

    double total = 0.0;
    for (double loss : losses) total += loss;
    return total / static_cast<double>(EVAL_WINDOWS);
}

// tinyllm train [text file] [steps] [model file] [--options]
static void train(const std::string& path, std::size_t steps,
                  const std::string& model_path, const TrainOptions& opt) {
    Dataset data = make_dataset(load_text(path));
    std::cout << "Loaded " << path << ": vocab " << data.tokenizer.vocab_size()
              << ", " << data.train.size() << " train / " << data.val.size()
              << " held-out characters\n";

    // GPT's constructor checks the sizes (e.g. heads must divide d_model).
    GPTConfig config{data.tokenizer.vocab_size(), opt.d_model, opt.num_heads,
                     opt.num_layers, opt.seq_len};
    std::mt19937 rng(SEED);
    GPT model = GPT::random(config, rng);
    Adam adam(config, opt.learning_rate);

    std::size_t num_params = 0;
    for (const Matrix* p : parameters(static_cast<const GPT&>(model))) {
        num_params += p->rows() * p->cols();
    }
    std::cout << "Model: " << num_params << " weights (d_model " << opt.d_model
              << ", " << opt.num_layers << " layers, " << opt.num_heads << " heads), "
              << steps << " steps of " << opt.batch_size << " x " << opt.seq_len
              << " characters, learning rate " << opt.learning_rate << "\n\n";

    auto start = std::chrono::steady_clock::now();

    for (std::size_t step = 1; step <= steps; step++) {
        // Average the gradients of several windows for a steadier step.
        GPT grads(config);
        std::vector<Matrix*> sum = parameters(grads);
        for (Matrix* p : sum) *p = Matrix(p->rows(), p->cols());

        // Draw windows first, on this thread: rng isn't thread-safe, and the
        // same draw order keeps runs identical to the single-threaded version.
        std::vector<Window> windows;
        for (std::size_t b = 0; b < opt.batch_size; b++) {
            windows.push_back(random_window(data.train, opt.seq_len, rng));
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
        for (Matrix* p : sum) *p = scale(*p, 1.0 / static_cast<double>(opt.batch_size));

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

// Parses a positive whole number; std::stoul alone would accept "-5" (and
// wrap it to a huge number) or "12abc".
static std::size_t parse_count(const std::string& text, const std::string& what) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos ||
        std::stoull(text) == 0) {
        throw std::invalid_argument(what + " must be a positive whole number, got '" +
                                    text + "'.");
    }
    return static_cast<std::size_t>(std::stoull(text));
}

static double parse_positive(const std::string& text, const std::string& what) {
    std::size_t used = 0;
    double value = 0.0;
    try { value = std::stod(text, &used); } catch (const std::exception&) {}
    if (used != text.size() || !(value > 0.0)) {
        throw std::invalid_argument(what + " must be a positive number, got '" +
                                    text + "'.");
    }
    return value;
}

// Splits "--name value" pairs off args into opt; returns what's left.
static std::vector<std::string> take_train_options(const std::vector<std::string>& args,
                                                   TrainOptions& opt) {
    std::vector<std::string> rest;
    for (std::size_t i = 0; i < args.size(); i++) {
        const std::string& a = args[i];
        if (a.rfind("--", 0) != 0) {
            rest.push_back(a);
            continue;
        }
        if (i + 1 >= args.size()) {
            throw std::invalid_argument("option " + a + " needs a value.");
        }
        const std::string& v = args[++i];
        if (a == "--d-model") opt.d_model = parse_count(v, a);
        else if (a == "--heads") opt.num_heads = parse_count(v, a);
        else if (a == "--layers") opt.num_layers = parse_count(v, a);
        else if (a == "--seq-len") opt.seq_len = parse_count(v, a);
        else if (a == "--batch") opt.batch_size = parse_count(v, a);
        else if (a == "--lr") opt.learning_rate = parse_positive(v, a);
        else throw std::invalid_argument("unknown option " + a + ".");
    }
    return rest;
}

static void print_usage() {
    TrainOptions d;
    std::cout << "Usage:\n"
              << "  tinyllm train [text file] [steps] [model file] [options]\n"
              << "      defaults: data/names.txt 2000 " << DEFAULT_MODEL << "\n"
              << "      options (default):  --d-model N (" << d.d_model
              << ")  --layers N (" << d.num_layers << ")  --heads N (" << d.num_heads
              << ")\n"
              << "                          --seq-len N (" << d.seq_len
              << ")  --batch N (" << d.batch_size << ")  --lr X (" << d.learning_rate
              << ")\n"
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
            TrainOptions opt;
            std::vector<std::string> pos = take_train_options(
                std::vector<std::string>(args.begin() + 1, args.end()), opt);
            auto p = [&](std::size_t i, const std::string& fallback) {
                return i < pos.size() ? pos[i] : fallback;
            };
            if (pos.size() > 3) {
                throw std::invalid_argument("train takes at most 3 plain arguments, got " +
                                            std::to_string(pos.size()) + ".");
            }
            train(p(0, "data/names.txt"), parse_count(p(1, "2000"), "steps"),
                  p(2, DEFAULT_MODEL), opt);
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
