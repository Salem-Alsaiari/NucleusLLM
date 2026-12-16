#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <iostream>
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
// tiny character-level model, enough for names; stories want e.g.
//   --vocab 2048 --d-model 256 --layers 4 --heads 8 --seq-len 128
struct TrainOptions {
    std::size_t vocab_size = 0;     // BPE tokens; 0 = one token per character
    std::size_t d_model = 32;
    std::size_t num_heads = 4;      // must divide d_model
    std::size_t num_layers = 2;
    std::size_t seq_len = 16;       // context length in tokens
    std::size_t batch_size = 8;     // windows averaged per step
    double learning_rate = 3e-3;    // peak, reached after warmup
    std::size_t warmup = 100;       // steps of linear warmup (capped at the run length)
    double clip = 1.0;              // max gradient norm
};

const std::size_t EVAL_EVERY = 100;   // steps between progress reports
const std::size_t EVAL_WINDOWS = 32;  // windows averaged for each reported loss
const unsigned SEED = 1337;
const char* DEFAULT_MODEL = "models/model.bin";
const std::size_t MAX_MESSAGE_TOKENS = 400;  // safety limit per message (a story is ~250)

// count random windows stacked into one batch (see gpt_forward_cached).
static Window random_batch(const std::vector<std::size_t>& data, std::size_t seq_len,
                           std::size_t count, std::mt19937& rng) {
    Window batch;
    for (std::size_t k = 0; k < count; k++) {
        Window w = random_window(data, seq_len, rng);
        batch.ids.insert(batch.ids.end(), w.ids.begin(), w.ids.end());
        batch.targets.insert(batch.targets.end(), w.targets.begin(), w.targets.end());
    }
    return batch;
}

// Average loss over random windows, without training.
static double estimate_loss(const GPT& model, const std::vector<std::size_t>& data,
                            std::mt19937& rng) {
    Window batch = random_batch(data, model.config.max_seq_len, EVAL_WINDOWS, rng);
    return cross_entropy(gpt_forward_cached(model, batch.ids, EVAL_WINDOWS).logits,
                         batch.targets);
}

// tinyllm train [text file] [steps] [model file] [--options]
static void train(const std::string& path, std::size_t steps,
                  const std::string& model_path, const TrainOptions& opt) {
    std::string text = load_text(path);
    if (opt.vocab_size > 0) std::cout << "Learning " << opt.vocab_size << " BPE tokens...\n";
    Dataset data = make_dataset(text, 0.1, opt.vocab_size);
    const double tokens = static_cast<double>(data.train.size() + data.val.size());
    std::cout << "Loaded " << path << ": vocab " << data.tokenizer.vocab_size()
              << ", " << data.train.size() << " train / " << data.val.size()
              << " held-out tokens (" << static_cast<double>(text.size()) / tokens
              << " characters per token)\n";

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
              << " tokens\nLearning rate: warmup " << std::min(opt.warmup, steps)
              << " steps to " << opt.learning_rate << ", cosine decay to "
              << opt.learning_rate * 0.1 << "; gradient norm clipped at " << opt.clip
              << "\n\n";

    auto start = std::chrono::steady_clock::now();

    for (std::size_t step = 1; step <= steps; step++) {
        // Several windows stacked into one batch give a steadier step (the
        // loss is their average). One tall batch means big multiplies, which
        // the kernel splits across threads.
        Window batch = random_batch(data.train, opt.seq_len, opt.batch_size, rng);
        GPT grads = gpt_loss_and_grads(model, batch.ids, batch.targets,
                                       opt.batch_size).grads;
        const double grad_norm = clip_grad_norm(grads, opt.clip);
        const double lr = lr_schedule(step, steps, opt.learning_rate, opt.warmup);
        adam.set_learning_rate(lr);
        adam.step(model, grads);

        if (step % EVAL_EVERY == 0 || step == 1 || step == steps) {
            double seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count();
            std::cout << "step " << step
                      << "  train loss " << estimate_loss(model, data.train, rng)
                      << "  held-out loss " << estimate_loss(model, data.val, rng)
                      << "  lr " << lr << "  grad norm " << grad_norm
                      << "  (" << seconds << " s)\n";
        }
    }

    save_checkpoint(model_path, model, data.tokenizer);
    std::cout << "\nSaved model to " << model_path << "\n";
}

// tinyllm generate [model file] [count] [temperature] [prompt]
// Writes count separate messages (names, stories). Each starts fresh with the
// prompt and ends when the model itself writes the end marker: END_OF_TEXT
// if the training text had story separators, otherwise a newline.
static void generate_text(const std::string& model_path, std::size_t count,
                          double temperature, const std::string& prompt_text) {
    Checkpoint cp = load_checkpoint(model_path);

    // A new seed each run, so each run gives different text.
    std::random_device seed_source;
    std::mt19937 rng(seed_source());

    // Both markers are chunks of their own, so never merged: always one token.
    const std::string& base = cp.tokenizer.base_chars();
    char end_char = END_OF_TEXT;
    if (base.find(end_char) == std::string::npos) end_char = '\n';
    if (base.find(end_char) == std::string::npos) {
        throw std::runtime_error(
            "this model never saw a newline or end of text, so it can't mark where a message ends."
        );
    }
    const std::string end(1, end_char);
    std::size_t stop = cp.tokenizer.encode(end)[0];

    // Leading end marker: tells the model a new message is starting.
    std::vector<std::size_t> prompt = cp.tokenizer.encode(end + prompt_text);

    for (std::size_t i = 0; i < count; i++) {
        std::vector<std::size_t> out = generate(cp.model, prompt, MAX_MESSAGE_TOKENS,
                                                rng, temperature, stop);
        std::string text = cp.tokenizer.decode(out).substr(1);  // drop leading marker
        if (!text.empty() && text.back() == end_char) {
            text.pop_back();
        } else {
            text += "...";  // hit the length limit before the model ended it
        }
        std::cout << text << "\n";
        if (end_char == END_OF_TEXT) std::cout << "\n";  // blank line between stories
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
        if (a == "--vocab") opt.vocab_size = parse_count(v, a);
        else if (a == "--d-model") opt.d_model = parse_count(v, a);
        else if (a == "--heads") opt.num_heads = parse_count(v, a);
        else if (a == "--layers") opt.num_layers = parse_count(v, a);
        else if (a == "--seq-len") opt.seq_len = parse_count(v, a);
        else if (a == "--batch") opt.batch_size = parse_count(v, a);
        else if (a == "--lr") opt.learning_rate = parse_positive(v, a);
        else if (a == "--warmup") opt.warmup = parse_count(v, a);
        else if (a == "--clip") opt.clip = parse_positive(v, a);
        else throw std::invalid_argument("unknown option " + a + ".");
    }
    return rest;
}

static void print_usage() {
    TrainOptions d;
    std::cout << "Usage:\n"
              << "  tinyllm train [text file] [steps] [model file] [options]\n"
              << "      defaults: data/names.txt 2000 " << DEFAULT_MODEL << "\n"
              << "      options (default):  --vocab N (0 = characters)  --d-model N (" << d.d_model
              << ")  --layers N (" << d.num_layers << ")  --heads N (" << d.num_heads
              << ")\n"
              << "                          --seq-len N (" << d.seq_len
              << ")  --batch N (" << d.batch_size << ")  --lr X (" << d.learning_rate
              << ")\n"
              << "                          --warmup N (" << d.warmup << ")  --clip X ("
              << d.clip << ")\n"
              << "      the learning rate warms up to --lr, then decays to a tenth of it\n"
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
