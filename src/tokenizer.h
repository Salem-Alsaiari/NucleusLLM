#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <array>
#include <cstddef>
#include <string>
#include <vector>

// One token per character. The vocabulary is every distinct character
// in the training text, sorted, so the same text always gives the same IDs.
// shortcut: works on bytes, so a multi-byte UTF-8 character becomes several
// tokens; fine for ASCII text, switch to BPE or UTF-8 decoding for anything else.
class CharTokenizer {
private:
    std::string chars_;             // id -> character
    std::array<int, 256> ids_;      // character -> id, -1 if not in vocabulary

public:
    explicit CharTokenizer(const std::string& text);

    std::size_t vocab_size() const;

    // Every character in the vocabulary, sorted (id order). Passing this
    // string to the constructor rebuilds the exact same tokenizer.
    const std::string& vocabulary() const;

    std::vector<std::size_t> encode(const std::string& text) const;
    std::string decode(const std::vector<std::size_t>& ids) const;
};

#endif
