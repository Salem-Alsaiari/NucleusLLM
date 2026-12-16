#include "tokenizer.h"

#include <algorithm>
#include <stdexcept>

CharTokenizer::CharTokenizer(const std::string& text) {
    if (text.empty()) {
        throw std::invalid_argument("CharTokenizer: training text is empty.");
    }

    chars_ = text;
    std::sort(chars_.begin(), chars_.end());
    chars_.erase(std::unique(chars_.begin(), chars_.end()), chars_.end());

    ids_.fill(-1);
    for (std::size_t id = 0; id < chars_.size(); id++) {
        ids_[static_cast<unsigned char>(chars_[id])] = static_cast<int>(id);
    }
}

std::size_t CharTokenizer::vocab_size() const {
    return chars_.size();
}

const std::string& CharTokenizer::vocabulary() const {
    return chars_;
}

std::vector<std::size_t> CharTokenizer::encode(const std::string& text) const {
    std::vector<std::size_t> ids;
    ids.reserve(text.size());

    for (char c : text) {
        int id = ids_[static_cast<unsigned char>(c)];
        if (id < 0) {
            throw std::invalid_argument(
                std::string("encode: character '") + c + "' (byte " +
                std::to_string(static_cast<unsigned char>(c)) +
                ") is not in the vocabulary."
            );
        }
        ids.push_back(static_cast<std::size_t>(id));
    }

    return ids;
}

std::string CharTokenizer::decode(const std::vector<std::size_t>& ids) const {
    std::string text;
    text.reserve(ids.size());

    for (std::size_t id : ids) {
        if (id >= chars_.size()) {
            throw std::out_of_range(
                "decode: token id " + std::to_string(id) +
                " is out of range (vocab size " +
                std::to_string(chars_.size()) + ")."
            );
        }
        text += chars_[id];
    }

    return text;
}
