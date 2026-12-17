#include "data.h"

#include <array>
#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

std::string load_text(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("load_text: can't open '" + path + "'.");
    }

    std::string raw((std::istreambuf_iterator<char>(file)),
                    std::istreambuf_iterator<char>());

    if (raw.find(END_OF_TEXT) != std::string::npos) {
        throw std::runtime_error("load_text: '" + path +
                                 "' contains byte 3, which is reserved for end of text.");
    }

    std::string text;
    text.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); i++) {
        if (raw.compare(i, END_OF_TEXT_MARKER.size(), END_OF_TEXT_MARKER) == 0) {
            // "story.\n<|endoftext|>\n\n\nNext" -> "story.<EOT>Next"
            while (!text.empty() && text.back() == '\n') text.pop_back();
            i += END_OF_TEXT_MARKER.size();
            while (i < raw.size() && (raw[i] == '\n' || raw[i] == '\r')) i++;
            text += END_OF_TEXT;
            i--;  // the loop's i++ moves to the next character
            continue;
        }
        if (raw[i] == '\r' && i + 1 < raw.size() && raw[i + 1] == '\n') continue;
        text += raw[i];
    }

    if (text.empty()) {
        throw std::runtime_error("load_text: '" + path + "' is empty.");
    }
    return text;
}

Dataset make_dataset(const std::string& text, double val_fraction,
                     std::size_t vocab_size) {
    // shortcut: merges are learned from the first 200 MB only, because
    // learning is single-threaded and slow on GBs of text, and common pairs
    // are already clear by then. Raise it if a bigger vocab needs more text.
    const std::size_t TOKENIZER_SAMPLE = std::size_t{200} << 20;
    if (text.size() <= TOKENIZER_SAMPLE) {
        return make_dataset(text, val_fraction, Tokenizer(text, vocab_size));
    }
    // The base vocabulary still needs every byte of the whole text, or encode
    // would reject ones that only appear later: append the missing ones.
    std::string sample = text.substr(0, TOKENIZER_SAMPLE);
    std::array<bool, 256> seen{};
    for (char c : sample) seen[static_cast<unsigned char>(c)] = true;
    for (char c : text) {
        if (!seen[static_cast<unsigned char>(c)]) {
            seen[static_cast<unsigned char>(c)] = true;
            sample += c;
        }
    }
    return make_dataset(text, val_fraction, Tokenizer(sample, vocab_size));
}

Dataset make_dataset(const std::string& text, double val_fraction,
                     const Tokenizer& tokenizer) {
    if (!(val_fraction > 0.0 && val_fraction < 1.0)) {
        throw std::invalid_argument(
            "make_dataset: val_fraction must be between 0 and 1."
        );
    }

    std::vector<std::size_t> ids = tokenizer.encode(text);

    std::size_t n_val = static_cast<std::size_t>(
        std::ceil(static_cast<double>(ids.size()) * val_fraction));
    if (n_val == 0 || n_val >= ids.size()) {
        throw std::invalid_argument(
            "make_dataset: text of " + std::to_string(ids.size()) +
            " tokens is too short to split."
        );
    }
    std::size_t n_train = ids.size() - n_val;

    // Copy only the held-out tail and reuse ids as the training part, so a
    // multi-GB text isn't held twice.
    std::vector<std::size_t> val(ids.begin() + n_train, ids.end());
    ids.resize(n_train);
    return {tokenizer, std::move(ids), std::move(val)};
}

Window random_window(const std::vector<std::size_t>& data, std::size_t seq_len,
                     std::mt19937& rng) {
    if (seq_len == 0 || data.size() < seq_len + 1) {
        throw std::invalid_argument(
            "random_window: need at least " + std::to_string(seq_len + 1) +
            " tokens for a window of " + std::to_string(seq_len) +
            ", have " + std::to_string(data.size()) + "."
        );
    }

    std::uniform_int_distribution<std::size_t> pick(0, data.size() - seq_len - 1);
    std::size_t start = pick(rng);

    return {std::vector<std::size_t>(data.begin() + start, data.begin() + start + seq_len),
            std::vector<std::size_t>(data.begin() + start + 1,
                                     data.begin() + start + seq_len + 1)};
}
