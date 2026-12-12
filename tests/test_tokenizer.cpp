#undef NDEBUG  // keep asserts on even in optimized builds
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "tokenizer.h"

template <typename F>
static bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

int main() {
    CharTokenizer tok("hello world");

    // Distinct characters, sorted: ' ', d, e, h, l, o, r, w
    assert(tok.vocab_size() == 8);
    assert((tok.encode(" dehlorw") == std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7}));
    assert((tok.encode("hello") == std::vector<std::size_t>{3, 2, 4, 4, 5}));

    // Round trip
    assert(tok.decode(tok.encode("hello world")) == "hello world");
    assert(tok.decode(tok.encode("")) == "");

    // Same text always gives the same vocabulary, regardless of order
    assert(CharTokenizer("dlrow olleh").encode("hello") == tok.encode("hello"));

    // Unknown characters and ids are errors, not silent garbage
    assert(throws([&] { tok.encode("hi"); }));
    assert(throws([&] { tok.decode({8}); }));
    assert(throws([] { CharTokenizer(""); }));

    // Non-letter bytes like newline work too
    CharTokenizer lines("a\nb");
    assert(lines.decode(lines.encode("b\na")) == "b\na");

    std::cout << "All tokenizer tests passed.\n";
    return 0;
}
