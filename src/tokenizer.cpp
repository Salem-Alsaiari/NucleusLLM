#include "tokenizer.h"

#include <algorithm>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string_view>

static std::uint64_t pair_key(std::size_t left, std::size_t right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint64_t>(right);
}

static bool is_letter(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static bool is_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}

// Calls f on each chunk of text, in order (see tokenizer.h). The chunks
// joined back together are exactly text.
template <typename F>
static void for_each_chunk(std::string_view text, F f) {
    const std::size_t n = text.size();
    std::size_t i = 0;
    while (i < n) {
        const std::size_t start = i;
        // A space joins the word or number right after it: " rabbit".
        if (text[i] == ' ' && i + 1 < n &&
            (is_letter(text[i + 1]) || is_digit(text[i + 1]))) {
            i++;
        }
        const unsigned char c = text[i];
        if (is_letter(c)) {
            while (i < n && is_letter(text[i])) i++;
        } else if (is_digit(c)) {
            while (i < n && is_digit(text[i])) i++;
        } else {
            i++;  // anything else is a chunk of its own
        }
        f(text.substr(start, i - start));
    }
}

// Replaces every non-overlapping left+right pair in ids, left to right.
static void apply_merge(std::vector<std::size_t>& ids, const Tokenizer::Merge& merge,
                        std::size_t new_id) {
    std::size_t out = 0;
    for (std::size_t k = 0; k < ids.size();) {
        if (k + 1 < ids.size() && ids[k] == merge.first && ids[k + 1] == merge.second) {
            ids[out++] = new_id;
            k += 2;
        } else {
            ids[out++] = ids[k++];
        }
    }
    ids.resize(out);
}

void Tokenizer::set_base(const std::string& base_chars) {
    if (base_chars.empty()) {
        throw std::invalid_argument("Tokenizer: the base vocabulary is empty.");
    }
    // Unique, but any order: the order defines the ids. (Training uses byte
    // order; files from the old CharTokenizer are in signed-char order, which
    // puts bytes >= 128 first, and must keep it to keep their ids.)
    std::array<bool, 256> seen{};
    for (char c : base_chars) {
        if (seen[static_cast<unsigned char>(c)]) {
            throw std::invalid_argument("Tokenizer: base characters must be unique.");
        }
        seen[static_cast<unsigned char>(c)] = true;
    }

    base_ = base_chars;
    byte_ids_.fill(-1);
    pieces_.clear();
    merges_.clear();
    rank_.clear();
    for (std::size_t id = 0; id < base_.size(); id++) {
        byte_ids_[static_cast<unsigned char>(base_[id])] = static_cast<int>(id);
        pieces_.emplace_back(1, base_[id]);
    }
}

void Tokenizer::add_merge(const Merge& merge) {
    if (merge.first >= pieces_.size() || merge.second >= pieces_.size()) {
        throw std::invalid_argument("Tokenizer: a merge uses a token id that doesn't exist yet.");
    }
    if (!rank_.emplace(pair_key(merge.first, merge.second), merges_.size()).second) {
        throw std::invalid_argument("Tokenizer: the same pair is merged twice.");
    }
    merges_.push_back(merge);
    pieces_.push_back(pieces_[merge.first] + pieces_[merge.second]);
}

Tokenizer::Tokenizer(const std::string& text, std::size_t vocab_size) {
    if (text.empty()) {
        throw std::invalid_argument("Tokenizer: training text is empty.");
    }

    // Base vocabulary: every distinct byte, in byte order.
    std::array<bool, 256> seen{};
    for (char c : text) seen[static_cast<unsigned char>(c)] = true;
    std::string base;
    for (std::size_t b = 0; b < 256; b++) {
        if (seen[b]) base += static_cast<char>(b);
    }
    set_base(base);

    if (vocab_size == 0) return;  // characters only
    if (vocab_size < base_.size()) {
        throw std::invalid_argument(
            "Tokenizer: vocab_size " + std::to_string(vocab_size) +
            " is smaller than the " + std::to_string(base_.size()) +
            " distinct characters in the text."
        );
    }

    // Count each distinct chunk once; training then works on (chunk, count)
    // pairs instead of the whole text. Single bytes can't merge, so skip them.
    std::unordered_map<std::string, std::size_t> chunk_counts;
    for_each_chunk(text, [&](std::string_view chunk) {
        if (chunk.size() >= 2) chunk_counts[std::string(chunk)]++;
    });
    std::vector<std::vector<std::size_t>> words;
    std::vector<std::size_t> counts;
    for (const auto& [chunk, count] : chunk_counts) {
        std::vector<std::size_t> ids;
        for (char c : chunk) ids.push_back(static_cast<std::size_t>(byte_ids_[static_cast<unsigned char>(c)]));
        words.push_back(std::move(ids));
        counts.push_back(count);
    }

    // shortcut: recounts every pair after each merge (seconds for a few
    // thousand merges on ~20 MB); update counts incrementally if that's slow.
    while (pieces_.size() < vocab_size) {
        std::unordered_map<std::uint64_t, std::size_t> pair_counts;
        for (std::size_t w = 0; w < words.size(); w++) {
            const std::vector<std::size_t>& ids = words[w];
            for (std::size_t k = 0; k + 1 < ids.size(); k++) {
                pair_counts[pair_key(ids[k], ids[k + 1])] += counts[w];
            }
        }

        // Most frequent pair; ties go to the smallest key, so the result
        // never depends on the hash map's iteration order.
        std::uint64_t best = 0;
        std::size_t best_count = 0;
        for (const auto& [key, count] : pair_counts) {
            if (count > best_count || (count == best_count && key < best)) {
                best = key;
                best_count = count;
            }
        }
        if (best_count < 2) break;  // nothing repeats: more merges can't help

        const Merge merge{static_cast<std::size_t>(best >> 32),
                          static_cast<std::size_t>(best & 0xffffffffu)};
        add_merge(merge);
        const std::size_t new_id = pieces_.size() - 1;
        for (std::vector<std::size_t>& ids : words) apply_merge(ids, merge, new_id);
    }
}

Tokenizer Tokenizer::from_parts(const std::string& base_chars,
                                const std::vector<Merge>& merges) {
    Tokenizer tokenizer;
    tokenizer.set_base(base_chars);
    for (const Merge& merge : merges) tokenizer.add_merge(merge);
    return tokenizer;
}

std::size_t Tokenizer::vocab_size() const {
    return pieces_.size();
}

const std::string& Tokenizer::base_chars() const {
    return base_;
}

const std::vector<Tokenizer::Merge>& Tokenizer::merges() const {
    return merges_;
}

const std::string& Tokenizer::token_text(std::size_t id) const {
    if (id >= pieces_.size()) {
        throw std::out_of_range(
            "token_text: token id " + std::to_string(id) +
            " is out of range (vocab size " + std::to_string(pieces_.size()) + ")."
        );
    }
    return pieces_[id];
}

// Bytes to ids, then apply merges in the order they were learned: always
// the earliest-learned pair present, exactly as training built them.
std::vector<std::size_t> Tokenizer::encode_chunk(const std::string& chunk) const {
    std::vector<std::size_t> ids;
    ids.reserve(chunk.size());
    for (char c : chunk) {
        int id = byte_ids_[static_cast<unsigned char>(c)];
        if (id < 0) {
            throw std::invalid_argument(
                std::string("encode: character '") + c + "' (byte " +
                std::to_string(static_cast<unsigned char>(c)) +
                ") is not in the vocabulary."
            );
        }
        ids.push_back(static_cast<std::size_t>(id));
    }

    while (ids.size() >= 2 && !rank_.empty()) {
        std::size_t best_rank = std::numeric_limits<std::size_t>::max();
        for (std::size_t k = 0; k + 1 < ids.size(); k++) {
            auto it = rank_.find(pair_key(ids[k], ids[k + 1]));
            if (it != rank_.end() && it->second < best_rank) best_rank = it->second;
        }
        if (best_rank == std::numeric_limits<std::size_t>::max()) break;
        apply_merge(ids, merges_[best_rank], base_.size() + best_rank);
    }
    return ids;
}

std::vector<std::size_t> Tokenizer::encode(const std::string& text) const {
    if (merges_.empty()) return encode_chunk(text);  // characters only

    // Cut the text into ~8 MB pieces and encode them in parallel. Each cut is
    // just before a byte that isn't a letter, digit or space: such a byte
    // always ends the chunk before it and starts its own, so the pieces
    // joined give exactly what one pass over the whole text would.
    const std::size_t PIECE = std::size_t{8} << 20;
    std::vector<std::size_t> cuts{0};
    while (cuts.back() < text.size()) {
        std::size_t c = std::min(cuts.back() + PIECE, text.size());
        while (c < text.size() && (is_letter(text[c]) || is_digit(text[c]) || text[c] == ' ')) c++;
        cuts.push_back(c);
    }

    const long pieces = static_cast<long>(cuts.size() - 1);
    std::vector<std::vector<std::size_t>> parts(pieces);
    std::vector<std::exception_ptr> errors(pieces);  // an exception can't leave an omp loop
    #pragma omp parallel for schedule(dynamic)
    for (long p = 0; p < pieces; p++) {
        try {
            // Text repeats the same words constantly, so encode each distinct
            // chunk once. The cache is local, so encode stays thread-safe.
            std::unordered_map<std::string, std::vector<std::size_t>> cache;
            std::vector<std::size_t>& ids = parts[p];
            const std::string_view piece = std::string_view(text).substr(cuts[p], cuts[p + 1] - cuts[p]);
            ids.reserve(piece.size() / 3);
            for_each_chunk(piece, [&](std::string_view chunk) {
                auto [it, inserted] = cache.try_emplace(std::string(chunk));
                if (inserted) it->second = encode_chunk(it->first);
                ids.insert(ids.end(), it->second.begin(), it->second.end());
            });
        } catch (...) {
            errors[p] = std::current_exception();
        }
    }
    for (const std::exception_ptr& e : errors) {
        if (e) std::rethrow_exception(e);  // the first one in text order
    }

    std::size_t total = 0;
    for (const auto& part : parts) total += part.size();
    std::vector<std::size_t> ids;
    ids.reserve(total);
    for (auto& part : parts) {
        ids.insert(ids.end(), part.begin(), part.end());
        std::vector<std::size_t>().swap(part);  // free as we go: GBs of text
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::size_t>& ids) const {
    std::string text;
    for (std::size_t id : ids) {
        if (id >= pieces_.size()) {
            throw std::out_of_range(
                "decode: token id " + std::to_string(id) +
                " is out of range (vocab size " + std::to_string(pieces_.size()) + ")."
            );
        }
        text += pieces_[id];
    }
    return text;
}
