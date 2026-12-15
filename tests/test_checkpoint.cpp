#include "test_util.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "checkpoint.h"

namespace fs = std::filesystem;

// Bit-exact equality (near() needs a tolerance above zero).
static bool same(const Matrix& A, const Matrix& B) {
    if (A.rows() != B.rows() || A.cols() != B.cols()) return false;
    for (std::size_t i = 0; i < A.rows(); i++)
        for (std::size_t j = 0; j < A.cols(); j++)
            if (A(i, j) != B(i, j)) return false;
    return true;
}

int main() {
    fs::path dir = fs::temp_directory_path() / "nucleus_test_checkpoint";
    fs::remove_all(dir);
    std::string path = (dir / "sub" / "model.bin").string();  // folders get created

    std::mt19937 rng(11);
    CharTokenizer tok("abc\nxyz");
    GPT model = GPT::random(GPTConfig{tok.vocab_size(), 8, 2, 2, 6}, rng, 0.5);

    // ---- round trip ----
    save_checkpoint(path, model, tok);
    assert(fs::exists(path) && !fs::exists(path + ".tmp"));
    Checkpoint loaded = load_checkpoint(path);

    assert(loaded.tokenizer.vocabulary() == tok.vocabulary());
    assert(loaded.model.config.d_model == 8 && loaded.model.config.num_layers == 2);
    std::vector<const Matrix*> a = parameters(static_cast<const GPT&>(model));
    std::vector<const Matrix*> b = parameters(static_cast<const GPT&>(loaded.model));
    assert(a.size() == b.size());
    for (std::size_t k = 0; k < a.size(); k++) assert(same(*a[k], *b[k]));

    // Same model -> same generated text
    std::mt19937 g1(4), g2(4);
    assert(generate(model, {0}, 20, g1) == generate(loaded.model, {0}, 20, g2));

    // Saving again over an existing file works
    save_checkpoint(path, loaded.model, loaded.tokenizer);
    assert(same(load_checkpoint(path).model.W_out, model.W_out));

    // ---- bad files ----
    assert(throws([&] { load_checkpoint((dir / "missing.bin").string()); }));

    std::string junk = (dir / "junk.bin").string();
    std::ofstream(junk, std::ios::binary) << "hello, not a model";
    assert(throws([&] { load_checkpoint(junk); }));

    // Cut short: every truncation point must fail cleanly
    std::ifstream full(path, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(full)), std::istreambuf_iterator<char>());
    full.close();
    std::string cut = (dir / "cut.bin").string();
    for (std::size_t len : {std::size_t{4}, std::size_t{20}, std::size_t{60},
                            bytes.size() / 2, bytes.size() - 1}) {
        std::ofstream(cut, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(len));
        assert(throws([&] { load_checkpoint(cut); }));
    }
    // Extra bytes on the end
    std::ofstream(cut, std::ios::binary) << bytes << "x";
    assert(throws([&] { load_checkpoint(cut); }));

    // Tokenizer that doesn't match the model
    assert(throws([&] { save_checkpoint(path, model, CharTokenizer("ab")); }));

    fs::remove_all(dir);
    std::cout << "All checkpoint tests passed.\n";
    return 0;
}
