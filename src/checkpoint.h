#ifndef CHECKPOINT_H
#define CHECKPOINT_H

#include <cstddef>
#include <random>
#include <string>

#include "model.h"
#include "optimizer.h"
#include "tokenizer.h"

// A trained model plus the tokenizer it was trained with. They must stay
// together: the model's token ids only mean something with that vocabulary.
struct Checkpoint {
    GPT model;
    Tokenizer tokenizer;
};

// Writes the model and tokenizer to path (parent folders are created).
// Writes to a temporary file first and renames it, so a crash mid-write
// can't destroy an existing checkpoint.
// File layout: "NUCLEUS3", the 5 config sizes, the tokenizer's base
// characters and its merges (count, then left/right id pairs),
// then every matrix from parameters(model) as rows, cols, values.
// shortcut: raw native-endian floats and uint64s, so files only load on
// little-endian machines (every normal PC); use a portable format if sharing.
void save_checkpoint(const std::string& path, const GPT& model,
                     const Tokenizer& tokenizer);

// Reads a file written by save_checkpoint. Throws on a missing file, a file
// that isn't a checkpoint, a shape mismatch or a file that ends early.
Checkpoint load_checkpoint(const std::string& path);

// Everything else training needs to continue exactly where it stopped:
// the step it finished, the random generator (which picks the windows),
// the weights, and Adam's running averages and step count. One file, so
// weights and optimizer state can never come from different steps.
// Written like save_checkpoint (temporary file, then rename).
// File layout: "NUCSTAT1", step, the generator's state as text (length,
// characters), then the matrices of the model, Adam's m and Adam's v, each
// in parameters() order as rows, cols, values.
void save_train_state(const std::string& path, std::size_t step,
                      const std::mt19937& rng, const GPT& model, const Adam& adam);

// Reads a file written by save_train_state into model, adam and rng, which
// must already have the right shapes (e.g. from load_checkpoint), and
// returns the step it finished. Throws on a missing or damaged file or a
// shape mismatch.
std::size_t load_train_state(const std::string& path, std::mt19937& rng,
                             GPT& model, Adam& adam);

#endif
