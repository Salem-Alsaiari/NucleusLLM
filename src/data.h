#ifndef DATA_H
#define DATA_H

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "tokenizer.h"

// Reads a whole text file. Windows line endings (\r\n) become \n so '\r'
// doesn't waste a vocabulary slot. Throws if the file can't be read or is empty.
std::string load_text(const std::string& path);

// A text turned into token ids and split into training and held-out parts.
struct Dataset {
    CharTokenizer tokenizer;            // built from the whole text
    std::vector<std::size_t> train;     // first (1 - val_fraction) of the ids
    std::vector<std::size_t> val;       // the rest, never trained on
};

// The split is by position (not random) so held-out text is a contiguous
// stretch the model never sees, which makes it an honest test.
Dataset make_dataset(const std::string& text, double val_fraction = 0.1);

// One training example: targets[i] is the token that comes after ids[i].
struct Window {
    std::vector<std::size_t> ids;
    std::vector<std::size_t> targets;
};

// A random stretch of seq_len + 1 tokens from data, split into ids (first
// seq_len) and targets (shifted one later). Throws if data is too short.
Window random_window(const std::vector<std::size_t>& data, std::size_t seq_len,
                     std::mt19937& rng);

#endif
