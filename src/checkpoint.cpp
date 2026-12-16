#include "checkpoint.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <vector>

// Version 3 adds the tokenizer's BPE merges. Version 2 (same, without
// merges) still loads, as a character tokenizer; version 1 (doubles) is
// rejected with a hint.
static const char MAGIC[8] = {'N', 'U', 'C', 'L', 'E', 'U', 'S', '3'};
static const char MAGIC_V2[8] = {'N', 'U', 'C', 'L', 'E', 'U', 'S', '2'};
static const char OLD_MAGIC[8] = {'N', 'U', 'C', 'L', 'E', 'U', 'S', '1'};

static void write_u64(std::ofstream& out, std::uint64_t value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

static std::uint64_t read_u64(std::ifstream& in, const std::string& path) {
    std::uint64_t value = 0;
    if (!in.read(reinterpret_cast<char*>(&value), sizeof(value))) {
        throw std::runtime_error("load_checkpoint: '" + path + "' ends early.");
    }
    return value;
}

void save_checkpoint(const std::string& path, const GPT& model,
                     const Tokenizer& tokenizer) {
    const GPTConfig& cfg = model.config;
    if (tokenizer.vocab_size() != cfg.vocab_size) {
        throw std::invalid_argument(
            "save_checkpoint: tokenizer has " + std::to_string(tokenizer.vocab_size()) +
            " characters but the model's vocab_size is " +
            std::to_string(cfg.vocab_size) + "."
        );
    }

    std::filesystem::path target(path);
    if (target.has_parent_path()) {
        std::filesystem::create_directories(target.parent_path());
    }
    std::filesystem::path temp = target;
    temp += ".tmp";

    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("save_checkpoint: can't write '" + temp.string() + "'.");
        }

        out.write(MAGIC, sizeof(MAGIC));
        for (std::size_t v : {cfg.vocab_size, cfg.d_model, cfg.num_heads,
                              cfg.num_layers, cfg.max_seq_len}) {
            write_u64(out, v);
        }

        const std::string& base = tokenizer.base_chars();
        write_u64(out, base.size());
        out.write(base.data(), static_cast<std::streamsize>(base.size()));
        write_u64(out, tokenizer.merges().size());
        for (const Tokenizer::Merge& m : tokenizer.merges()) {
            write_u64(out, m.first);
            write_u64(out, m.second);
        }

        std::vector<Scalar> buffer;
        for (const Matrix* p : parameters(model)) {
            write_u64(out, p->rows());
            write_u64(out, p->cols());
            buffer.clear();
            for (std::size_t i = 0; i < p->rows(); i++)
                for (std::size_t j = 0; j < p->cols(); j++) buffer.push_back((*p)(i, j));
            out.write(reinterpret_cast<const char*>(buffer.data()),
                      static_cast<std::streamsize>(buffer.size() * sizeof(Scalar)));
        }

        out.flush();
        if (!out) {
            throw std::runtime_error("save_checkpoint: writing '" + temp.string() + "' failed.");
        }
    }

    // Replace the old file only once the new one is completely written.
    std::filesystem::rename(temp, target);
}

Checkpoint load_checkpoint(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("load_checkpoint: can't open '" + path + "'.");
    }

    char magic[sizeof(MAGIC)] = {};
    in.read(magic, sizeof(magic));
    if (in && std::memcmp(magic, OLD_MAGIC, sizeof(OLD_MAGIC)) == 0) {
        throw std::runtime_error("load_checkpoint: '" + path + "' uses the old double "
                                 "format; retrain to make a new one.");
    }
    const bool v2 = in && std::memcmp(magic, MAGIC_V2, sizeof(MAGIC_V2)) == 0;
    if (!in || (!v2 && std::memcmp(magic, MAGIC, sizeof(MAGIC)) != 0)) {
        throw std::runtime_error("load_checkpoint: '" + path + "' is not a NucleusLLM checkpoint.");
    }

    GPTConfig cfg{};
    cfg.vocab_size = read_u64(in, path);
    cfg.d_model = read_u64(in, path);
    cfg.num_heads = read_u64(in, path);
    cfg.num_layers = read_u64(in, path);
    cfg.max_seq_len = read_u64(in, path);

    // Sizes are checked against vocab_size before allocating, so a damaged
    // file can't ask for gigabytes.
    std::uint64_t base_len = read_u64(in, path);
    if (base_len == 0 || base_len > 256 || base_len > cfg.vocab_size) {
        throw std::runtime_error("load_checkpoint: '" + path + "' has a damaged vocabulary.");
    }
    std::string base(base_len, '\0');
    if (!in.read(base.data(), static_cast<std::streamsize>(base_len))) {
        throw std::runtime_error("load_checkpoint: '" + path + "' ends early.");
    }

    std::vector<Tokenizer::Merge> merges;
    if (!v2) {
        std::uint64_t num_merges = read_u64(in, path);
        if (num_merges != cfg.vocab_size - base_len) {
            throw std::runtime_error("load_checkpoint: '" + path + "' has a damaged vocabulary.");
        }
        for (std::uint64_t k = 0; k < num_merges; k++) {
            std::uint64_t left = read_u64(in, path);
            std::uint64_t right = read_u64(in, path);
            merges.emplace_back(left, right);
        }
    }

    std::optional<Tokenizer> tokenizer;
    try {
        tokenizer = Tokenizer::from_parts(base, merges);  // checks sorting and ids
    } catch (const std::invalid_argument& e) {
        throw std::runtime_error("load_checkpoint: vocabulary is damaged (" +
                                 std::string(e.what()) + ").");
    }
    if (tokenizer->vocab_size() != cfg.vocab_size) {
        throw std::runtime_error(
            "load_checkpoint: tokenizer has " + std::to_string(tokenizer->vocab_size()) +
            " tokens but vocab_size is " + std::to_string(cfg.vocab_size) + "."
        );
    }

    // GPT(cfg) also re-checks the config sizes.
    Checkpoint checkpoint{GPT(cfg), std::move(*tokenizer)};

    std::vector<Scalar> buffer;
    for (Matrix* p : parameters(checkpoint.model)) {
        std::uint64_t rows = read_u64(in, path);
        std::uint64_t cols = read_u64(in, path);
        if (rows != p->rows() || cols != p->cols()) {
            throw std::runtime_error(
                "load_checkpoint: expected a " + std::to_string(p->rows()) + "x" +
                std::to_string(p->cols()) + " matrix, file has " +
                std::to_string(rows) + "x" + std::to_string(cols) + "."
            );
        }

        buffer.resize(rows * cols);
        if (!in.read(reinterpret_cast<char*>(buffer.data()),
                     static_cast<std::streamsize>(buffer.size() * sizeof(Scalar)))) {
            throw std::runtime_error("load_checkpoint: '" + path + "' ends early.");
        }
        std::size_t k = 0;
        for (std::size_t i = 0; i < rows; i++)
            for (std::size_t j = 0; j < cols; j++) (*p)(i, j) = buffer[k++];
    }

    if (in.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("load_checkpoint: '" + path + "' has extra data at the end.");
    }

    return checkpoint;
}
