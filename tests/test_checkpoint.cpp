#include "test_util.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "backward.h"
#include "checkpoint.h"
#include "optimizer.h"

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
    Tokenizer tok("abc\nxyz");
    GPT model = GPT::random(GPTConfig{tok.vocab_size(), 8, 2, 2, 6}, rng, 0.5);

    // ---- round trip ----
    save_checkpoint(path, model, tok);
    assert(fs::exists(path) && !fs::exists(path + ".tmp"));
    Checkpoint loaded = load_checkpoint(path);

    assert(loaded.tokenizer.base_chars() == tok.base_chars() && loaded.tokenizer.merges() == tok.merges());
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
    assert(throws([&] { save_checkpoint(path, model, Tokenizer("ab")); }));

    // ---- BPE tokenizer: merges survive the round trip ----
    std::string text = "the cat and the hat and the bat\n";
    Tokenizer bpe(text, 20);
    assert(!bpe.merges().empty());
    GPT bpe_model = GPT::random(GPTConfig{bpe.vocab_size(), 8, 2, 1, 6}, rng, 0.5);
    std::string bpe_path = (dir / "bpe.bin").string();
    save_checkpoint(bpe_path, bpe_model, bpe);
    Checkpoint bpe_loaded = load_checkpoint(bpe_path);
    assert(bpe_loaded.tokenizer.merges() == bpe.merges());
    assert(bpe_loaded.tokenizer.encode(text) == bpe.encode(text));

    // ---- Version 2 files (no merges section) still load ----
    // bytes is a no-merge version 3 file: magic, 5 sizes, base length, the
    // base characters, then the merge count. Dropping that count and
    // changing the magic gives exactly the old layout.
    std::string v2 = bytes;
    v2[7] = '2';
    const std::size_t merge_count_at = 8 + 5 * 8 + 8 + tok.base_chars().size();
    v2.erase(merge_count_at, 8);
    std::string v2_path = (dir / "v2.bin").string();
    std::ofstream(v2_path, std::ios::binary) << v2;
    Checkpoint old = load_checkpoint(v2_path);
    assert(old.tokenizer.merges().empty() && old.tokenizer.base_chars() == tok.base_chars());
    assert(same(old.model.W_out, model.W_out));

    // A damaged merge list (id that doesn't exist yet) is rejected
    std::ifstream bf(bpe_path, std::ios::binary);
    std::string bad((std::istreambuf_iterator<char>(bf)), std::istreambuf_iterator<char>());
    bf.close();
    const std::size_t first_merge_at = 8 + 5 * 8 + 8 + bpe.base_chars().size() + 8;
    bad[first_merge_at] = static_cast<char>(200);   // left id of merge 0 -> 200
    std::ofstream(bpe_path, std::ios::binary) << bad;
    assert(throws([&] { load_checkpoint(bpe_path); }));

    // ---- training state: stop + resume == one unbroken run ----
    {
        const GPTConfig cfg{tok.vocab_size(), 8, 2, 2, 6};
        const std::vector<std::size_t> ids = {0, 1, 2, 3, 4, 5}, targets = {1, 2, 3, 4, 5, 0};
        // One "training step" that also uses the generator, like train does.
        auto train_step = [&](GPT& m, Adam& a, std::mt19937& r) {
            GPT g = gpt_loss_and_grads(m, ids, targets).grads;
            clip_grad_norm(g, 1.0);
            a.set_learning_rate(0.01 + 0.001 * static_cast<double>(r() % 10));
            a.step(m, g);
        };

        std::mt19937 rng_a(5);
        GPT unbroken = GPT::random(cfg, rng_a, 0.5);
        Adam adam_a(cfg, 0.01);
        for (int s = 0; s < 6; s++) train_step(unbroken, adam_a, rng_a);

        std::mt19937 rng_b(5);
        GPT first = GPT::random(cfg, rng_b, 0.5);
        Adam adam_b(cfg, 0.01);
        for (int s = 0; s < 3; s++) train_step(first, adam_b, rng_b);
        std::string state_path = (dir / "model.bin.state").string();
        save_train_state(state_path, 3, rng_b, first, adam_b);

        // A fresh process: new model, optimizer and generator, then load.
        std::mt19937 rng_c(999);
        GPT resumed(cfg);
        Adam adam_c(cfg, 0.01);
        assert(load_train_state(state_path, rng_c, resumed, adam_c) == 3);
        assert(adam_c.steps() == 3);
        for (int s = 0; s < 3; s++) train_step(resumed, adam_c, rng_c);

        std::vector<const Matrix*> want = parameters(static_cast<const GPT&>(unbroken));
        std::vector<const Matrix*> got = parameters(static_cast<const GPT&>(resumed));
        for (std::size_t k = 0; k < want.size(); k++) assert(same(*want[k], *got[k]));
        assert(rng_a() == rng_c());

        // Wrong shapes, a cut-off file and a non-state file are rejected,
        // and leave the model untouched.
        GPT other(GPTConfig{tok.vocab_size(), 4, 2, 2, 6});
        Adam adam_o(other.config);
        assert(throws([&] { load_train_state(state_path, rng_c, other, adam_o); }));
        std::ifstream sf(state_path, std::ios::binary);
        std::string full((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
        sf.close();
        std::ofstream(state_path, std::ios::binary | std::ios::trunc)
            << full.substr(0, full.size() - 10);
        GPT before = resumed;
        assert(throws([&] { load_train_state(state_path, rng_c, resumed, adam_c); }));
        assert(same(before.W_out, resumed.W_out));
        assert(throws([&] { load_train_state(path, rng_c, resumed, adam_c); }));
        assert(throws([&] { load_train_state((dir / "missing").string(), rng_c, resumed, adam_c); }));
    }

    fs::remove_all(dir);
    std::cout << "All checkpoint tests passed.\n";
    return 0;
}
