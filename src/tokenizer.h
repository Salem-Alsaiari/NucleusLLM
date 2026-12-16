#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Byte-pair encoding (BPE), the tokenizer family GPT-2/3/4 use.
//
// It starts with one token per distinct byte in the training text (sorted,
// so the same text always gives the same ids), then repeatedly finds the
// most common pair of neighbouring tokens and adds it as a new token:
// "t"+"h" -> "th", then "th"+"e" -> "the", ... Common words end up as one
// token, rare ones as a few pieces, and any text made of known bytes can
// still be encoded.
//
// Text is first cut into chunks: a word or number run with its leading
// space (" rabbit", " 42"), or a single other character. Merges never cross
// a chunk, so tokens don't glue the end of one word to the next.
//
// With no merges this is exactly a character tokenizer.
// shortcut: bytes >= 128 (non-ASCII) are never merged, so each UTF-8
// character costs 2-4 tokens; fine for English, revisit for other languages.
class Tokenizer {
public:
    using Merge = std::pair<std::size_t, std::size_t>;  // left id, right id

    // Learns from text: its distinct bytes, plus merges until there are
    // vocab_size tokens (or no pair occurs twice any more).
    // vocab_size 0 means characters only, no merges.
    explicit Tokenizer(const std::string& text, std::size_t vocab_size = 0);

    // Rebuilds a learned tokenizer from base_chars() and merges().
    // Throws if they aren't valid (repeated bytes, a merge of unknown ids).
    // A named function, not a constructor: Tokenizer("ab", {}) would quietly
    // pick the training constructor ({} converts to vocab_size 0).
    static Tokenizer from_parts(const std::string& base_chars,
                                const std::vector<Merge>& merges);

    std::size_t vocab_size() const;

    // The single-byte tokens: ids 0 .. size-1, in this order (byte order
    // for a freshly trained tokenizer).
    const std::string& base_chars() const;

    // Merge k created token id base_chars().size() + k.
    const std::vector<Merge>& merges() const;

    // The text one token stands for.
    const std::string& token_text(std::size_t id) const;

    std::vector<std::size_t> encode(const std::string& text) const;
    std::string decode(const std::vector<std::size_t>& ids) const;

private:
    Tokenizer() = default;  // for from_parts

    std::string base_;
    std::array<int, 256> byte_ids_;                     // byte -> id, -1 if unknown
    std::vector<Merge> merges_;
    std::vector<std::string> pieces_;                   // id -> text
    std::unordered_map<std::uint64_t, std::size_t> rank_;  // pair -> merge index

    void set_base(const std::string& base_chars);
    void add_merge(const Merge& merge);
    std::vector<std::size_t> encode_chunk(const std::string& chunk) const;
};

#endif
