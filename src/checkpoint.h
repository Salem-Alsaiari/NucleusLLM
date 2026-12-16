#ifndef CHECKPOINT_H
#define CHECKPOINT_H

#include <string>

#include "model.h"
#include "tokenizer.h"

// A trained model plus the tokenizer it was trained with. They must stay
// together: the model's token ids only mean something with that vocabulary.
struct Checkpoint {
    GPT model;
    CharTokenizer tokenizer;
};

// Writes the model and tokenizer to path (parent folders are created).
// Writes to a temporary file first and renames it, so a crash mid-write
// can't destroy an existing checkpoint.
// File layout: "NUCLEUS1", the 5 config sizes, the vocabulary string,
// then every matrix from parameters(model) as rows, cols, values.
// shortcut: raw native-endian doubles and uint64s, so files only load on
// little-endian machines (every normal PC); use a portable format if sharing.
void save_checkpoint(const std::string& path, const GPT& model,
                     const CharTokenizer& tokenizer);

// Reads a file written by save_checkpoint. Throws on a missing file, a file
// that isn't a checkpoint, a shape mismatch or a file that ends early.
Checkpoint load_checkpoint(const std::string& path);

#endif
