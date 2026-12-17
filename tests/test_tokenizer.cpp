#undef NDEBUG  // keep asserts on even in optimized builds
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tokenizer.h"

template <typename F>
static bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

using Ids = std::vector<std::size_t>;

int main() {
    // ---- Characters only (vocab_size 0): one token per distinct byte ----
    Tokenizer tok("hello world");

    // Distinct characters, sorted: ' ', d, e, h, l, o, r, w
    assert(tok.vocab_size() == 8);
    assert(tok.merges().empty());
    assert((tok.encode(" dehlorw") == Ids{0, 1, 2, 3, 4, 5, 6, 7}));
    assert((tok.encode("hello") == Ids{3, 2, 4, 4, 5}));

    // Round trip
    assert(tok.decode(tok.encode("hello world")) == "hello world");
    assert(tok.decode(tok.encode("")) == "");

    // Same text always gives the same vocabulary, regardless of order
    assert(Tokenizer("dlrow olleh").encode("hello") == tok.encode("hello"));

    // Unknown characters and ids are errors, not silent garbage
    assert(throws([&] { tok.encode("hi"); }));
    assert(throws([&] { tok.decode({8}); }));
    assert(throws([&] { tok.token_text(8); }));
    assert(throws([] { Tokenizer(""); }));

    // Non-letter bytes like newline work too
    Tokenizer lines("a\nb");
    assert(lines.decode(lines.encode("b\na")) == "b\na");

    // ---- BPE: the textbook example, worked by hand ----
    // Base a=0 b=1 c=2 d=3. Pair counts: aa 4, ab 2, ... -> merge a+a = 4.
    // Then "aa"+a and a+b both occur twice; ties go to the smaller pair
    // (a, b) -> 5.
    Tokenizer bpe("aaabdaaabac", 6);
    assert(bpe.vocab_size() == 6);
    assert((bpe.merges() == std::vector<Tokenizer::Merge>{{0, 0}, {0, 1}}));
    assert(bpe.token_text(4) == "aa" && bpe.token_text(5) == "ab");
    // "aaab" -> aa, ab (earliest merge first: a+a, then a+b)
    assert((bpe.encode("aaab") == Ids{4, 5}));
    assert(bpe.decode(bpe.encode("aaabdaaabac")) == "aaabdaaabac");
    assert(bpe.encode("aaabdaaabac").size() < 11);

    // Asking for more tokens than the text can support just stops early.
    Tokenizer greedy("aaabdaaabac", 1000);
    assert(greedy.vocab_size() < 1000);
    assert(greedy.decode(greedy.encode("abacad")) == "abacad");

    // vocab_size below the number of distinct characters is an error
    assert(throws([] { Tokenizer("abcd", 3); }));

    // ---- BPE on sentence-like text ----
    std::string story;
    for (int i = 0; i < 30; i++) {
        story += "The cat sat on the mat. The dog sat too, 42 times!\n";
    }
    Tokenizer partial(story, 40);
    assert(partial.vocab_size() == 40);              // stops exactly where asked
    assert(partial.decode(partial.encode(story)) == story);

    // 20 distinct characters + every useful merge = 45 tokens (measured).
    Tokenizer words(story, 1000);
    assert(words.vocab_size() == 45);
    Ids ids = words.encode(story);
    assert(words.decode(ids) == story);              // exact round trip
    assert(ids.size() * 3 < story.size());           // much shorter than characters
    assert(words.encode(" cat").size() == 1);        // a common word is one token

    // Merges stay inside a chunk: a space only ever starts a token, and
    // newline and punctuation are never glued to anything.
    for (std::size_t id = 0; id < words.vocab_size(); id++) {
        const std::string& t = words.token_text(id);
        assert(t.find(' ', 1) == std::string::npos);
        if (t.size() > 1) {
            assert(t.find('\n') == std::string::npos && t.find('.') == std::string::npos);
        }
    }
    assert(words.encode("\n").size() == 1);

    // Text the tokenizer never saw still encodes, as long as its bytes are known
    assert(words.decode(words.encode("dog on cat")) == "dog on cat");
    assert(throws([&] { words.encode("zebra"); }));   // 'z' and 'b' never appeared

    // ---- Rebuilding from saved parts gives the same tokenizer ----
    Tokenizer rebuilt = Tokenizer::from_parts(words.base_chars(), words.merges());
    assert(rebuilt.vocab_size() == words.vocab_size());
    assert(rebuilt.encode(story) == ids);

    // Damaged parts are rejected
    assert(throws([] { Tokenizer::from_parts("aa", {}); }));                // not unique
    assert(throws([] { Tokenizer::from_parts("ab", {{0, 5}}); }));          // unknown id
    assert(throws([] { Tokenizer::from_parts("ab", {{0, 1}, {0, 1}}); }));  // merged twice
    assert(throws([] { Tokenizer::from_parts("", {}); }));                  // empty
    assert(Tokenizer::from_parts("ab", {{0, 1}}).token_text(2) == "ab");

    // Any byte order is kept as given, since it defines the ids. Old
    // checkpoints sorted as signed char, so bytes >= 128 came first.
    std::string old_order = std::string("\xC3") + "ab";
    Tokenizer old_tok = Tokenizer::from_parts(old_order, {});
    assert((old_tok.encode("a\xC3") == Ids{1, 0}));

    // ---- Long text is encoded in ~8 MB pieces: the cuts change nothing ----
    // ~9 MB, so the run cuts near 8 MB (inside a word, then moved to a '.').
    // Reference: cut by hand at a '.' near 3 MB, both halves under 8 MB.
    {
        const std::string sentences[] = {"The cat sat on 12 mats. ", "Tom ran far away.\n",
                                         "A dog, a frog and 345 logs. "};
        std::string big;
        for (std::size_t k = 0; big.size() < (std::size_t{9} << 20); k++) big += sentences[k % 3];
        Tokenizer bpe(big.substr(0, 4000), 120);
        const std::size_t cut = big.find('.', std::size_t{3} << 20);
        Ids expected = bpe.encode(big.substr(0, cut));
        Ids rest = bpe.encode(big.substr(cut));
        expected.insert(expected.end(), rest.begin(), rest.end());
        assert(bpe.encode(big) == expected);

        // An unknown byte in a later piece still throws.
        big[big.size() - 2] = 'z';
        assert(throws([&] { bpe.encode(big); }));
    }

    std::cout << "All tokenizer tests passed.\n";
    return 0;
}
