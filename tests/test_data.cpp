#include "test_util.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "data.h"

static std::string write_temp(const std::string& name, const std::string& contents) {
    std::filesystem::path p = std::filesystem::temp_directory_path() / name;
    std::ofstream(p, std::ios::binary) << contents;
    return p.string();
}

int main() {
    // ---- load_text ----
    std::string crlf = write_temp("nucleus_test_crlf.txt", "emma\r\nolivia\r\nava\n");
    assert(load_text(crlf) == "emma\nolivia\nava\n");
    std::string lone_r = write_temp("nucleus_test_r.txt", "a\rb");
    assert(load_text(lone_r) == "a\rb");  // only \r\n pairs are changed
    assert(throws([] { load_text("definitely/not/a/real/file.txt"); }));
    std::string empty = write_temp("nucleus_test_empty.txt", "");
    assert(throws([&] { load_text(empty); }));
    // End-of-text markers and the blank lines around them become one byte,
    // which BPE keeps as a single token.
    std::string eot = write_temp("nucleus_test_eot.txt",
        "One.\r\n<|endoftext|>\r\n\n\nTwo\nlines.\n<|endoftext|>\n");
    const std::string E(1, END_OF_TEXT);
    assert(load_text(eot) == "One." + E + "Two\nlines." + E);
    std::string story = load_text(eot);
    Tokenizer bpe(story + story + story, 20);
    std::vector<std::size_t> ids = bpe.encode(story);
    std::size_t marks = 0;
    for (std::size_t id : ids) marks += bpe.token_text(id) == E;
    assert(marks == 2 && bpe.decode(ids) == story);
    std::string reserved = write_temp("nucleus_test_reserved.txt", "a" + E + "b");
    assert(throws([&] { load_text(reserved); }));
    std::filesystem::remove(eot);
    std::filesystem::remove(reserved);
    std::filesystem::remove(crlf);
    std::filesystem::remove(lone_r);
    std::filesystem::remove(empty);

    // ---- make_dataset ----
    std::string text = "emma\nolivia\nava\nisabella\nsophia\n";  // 32 chars
    Dataset ds = make_dataset(text, 0.1);
    assert(ds.val.size() == 4 && ds.train.size() == 28);  // ceil(3.2) = 4 held out
    // Split is by position: train then val is the whole text
    std::vector<std::size_t> joined = ds.train;
    joined.insert(joined.end(), ds.val.begin(), ds.val.end());
    assert(ds.tokenizer.decode(joined) == text);
    // Tokenizer covers every character, including newline
    assert(ds.tokenizer.encode("\n").size() == 1);
    assert(throws([&] { make_dataset(text, 0.0); }));
    assert(throws([&] { make_dataset(text, 1.0); }));
    assert(throws([] { make_dataset("a", 0.5); }));

    // ---- random_window ----
    std::mt19937 rng(5);
    std::vector<std::size_t> data = {10, 11, 12, 13, 14, 15, 16, 17};
    std::set<std::size_t> starts;
    for (int k = 0; k < 500; k++) {
        Window w = random_window(data, 3, rng);
        assert(w.ids.size() == 3 && w.targets.size() == 3);
        for (std::size_t i = 0; i < 3; i++) {
            assert(w.targets[i] == w.ids[i] + 1);  // shifted by one
            if (i > 0) assert(w.ids[i] == w.ids[i - 1] + 1);  // contiguous
        }
        assert(w.targets.back() <= 17);  // never runs off the end
        starts.insert(w.ids.front());
    }
    assert(starts.size() == 5);  // every possible start (10..14) gets picked
    // Exact fit: only one window possible
    Window exact = random_window({1, 2, 3}, 2, rng);
    assert((exact.ids == std::vector<std::size_t>{1, 2}));
    assert((exact.targets == std::vector<std::size_t>{2, 3}));
    assert(throws([&] { random_window({1, 2}, 2, rng); }));
    assert(throws([&] { random_window(data, 0, rng); }));

    std::cout << "All data tests passed.\n";
    return 0;
}
