#ifndef DATA_H
#define DATA_H

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "tokenizer.h"

// Marks where one document (story) ends and the next begins. It's a byte no
// normal text uses, so the tokenizer gives it its own token (it's never part
// of a word, so it's never merged) without any change to the file format.
const char END_OF_TEXT = '\x03';
const std::string END_OF_TEXT_MARKER = "<|endoftext|>";  // how TinyStories writes it

// Reads a whole text file. Windows line endings (\r\n) become \n so '\r'
// doesn't waste a vocabulary slot. Each END_OF_TEXT_MARKER, with the blank
// lines around it, becomes one END_OF_TEXT. Throws if the file can't be read,
// is empty, or already contains the END_OF_TEXT byte.
std::string load_text(const std::string& path);

// A text turned into token ids and split into training and held-out parts.
struct Dataset {
    Tokenizer tokenizer;                // learned from the whole text
    std::vector<std::size_t> train;     // first (1 - val_fraction) of the ids
    std::vector<std::size_t> val;       // the rest, never trained on
};

// The split is by position (not random) so held-out text is a contiguous
// stretch the model never sees, which makes it an honest test.
// vocab_size is passed to Tokenizer: 0 means one token per character.
Dataset make_dataset(const std::string& text, double val_fraction = 0.1,
                     std::size_t vocab_size = 0);

// Same, with an existing tokenizer (e.g. a saved model's, to resume
// training): throws if text has a character it doesn't know.
Dataset make_dataset(const std::string& text, double val_fraction,
                     const Tokenizer& tokenizer);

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
