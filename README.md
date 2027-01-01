# NucleusLLM

A GPT-style language model written from scratch in C++20. No PyTorch, no math library, no ML framework: the matrix code, the tokenizer, the Transformer, backpropagation and the GPU kernels are all in this repository.

I built it to learn what frameworks like PyTorch normally hide.

- **Trained models of up to 27 million parameters** on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), on a laptop
- **GPU training 4.2x faster** than the optimized, multithreaded CPU version, on an integrated GPU
- **Every gradient checked** against numerical gradients, from single layers to the whole model

## A story it wrote

From the 27M model, given only "Once upon a time" (temperature 0.6, not edited):

> Once upon a time, there was a big, strong bear named Ben. Ben loved to play with his thick, round ball. One day, Ben went to the park to play with his ball.
>
> At the park, Ben saw a little girl named Lily. Lily was sad because she could not find her thick ball. Ben wanted to help Lily, so he said, "Don't worry, I will help you find your ball!"
>
> Ben and Lily looked everywhere for the ball. They looked under the trees, behind the bushes, and in the tall grass. Finally, they found the ball near the big tree. Lily was so happy! She said, "Thank you, Ben!"
>
> Ben and Lily played together all day. They had so much fun. When it was time to go home, they said goodbye to each other and went to their homes. Ben was happy to have a new friend and a fun day at the park.

## What's inside

| Part | What it does | Code |
|---|---|---|
| Tokenizer | Byte-pair encoding, learned from the training text | `src/tokenizer.cpp` |
| Model | Multi-head causal attention, pre-norm Transformer blocks, GELU, layer normalization | `src/model.cpp` |
| Backpropagation | Hand-written gradients for every operation | `src/backward.cpp` |
| Optimizer | Adam, learning-rate warmup with cosine decay, gradient clipping | `src/optimizer.cpp` |
| CPU math | Matrix multiply in 6x16 register tiles, OpenMP threads | `src/matrix.cpp` |
| GPU training | The whole training step as OpenCL kernels | `src/gpu.cpp` |
| Checkpoints | Save and resume, continuing exactly where CPU training stopped | `src/checkpoint.cpp` |

## Trained models

All use a vocabulary of 2,048 tokens and 8 attention heads, except the 12.3M model, which has 6.

| Parameters | Layers | Width | Context (tokens) | Training steps |
|---|---|---|---|---|
| 4.2M | 4 | 256 | 128 | 20,000 |
| 12.3M | 6 | 384 | 256 | 20,000 |
| 27.4M | 8 | 512 | 256 | 50,000 |

The trained models and the dataset are too big for the repository, so they aren't included.

## Speed

One full training step (forward, backward and Adam) on a batch of 8 windows:

| Model | CPU, all threads | GPU | Speedup |
|---|---|---|---|
| 4.2M | 189 ms | 57 ms | 3.3x |
| 12.3M | 1,074 ms | 258 ms | **4.2x** |

Measured on a Ryzen 7 5825U laptop (8 cores, 16 threads) with its integrated Radeon graphics. Both sides are optimized, so this isn't a comparison with a slow baseline.

What made the biggest difference:

- **Less traffic to the GPU.** Weights, gradients, activations and Adam's state stay in GPU memory. Each step sends only the token ids and reads back the loss and gradient norm.
- **Register tiles on the CPU.** Each 6x16 block of a result stays in AVX registers for the whole inner loop instead of going back to memory.
- **Reused memory.** A small pool keeps large matrices between steps, because fresh memory was costing time in Windows page faults.

To measure it yourself:

```sh
make profile                       # 4.2M model
make profile ARGS="384 6 256 6"    # 12.3M model: width, layers, context, heads
```

## Build

The Makefile is set up for Windows with [MSYS2](https://www.msys2.org). In its UCRT64 terminal, install the tools once:

```sh
pacman -S make mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-opencl-headers mingw-w64-ucrt-x86_64-opencl-icd
```

Then build:

```sh
make release
```

The program is built for your own processor (`-march=native`), so it may not run on an older one.

## Train

Download `TinyStoriesV2-GPT4-train.txt` from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) into a `data` folder, or use any plain text file. This trains the 4.2M model on the GPU:

```sh
./build/release/tinyllm.exe train data/TinyStoriesV2-GPT4-train.txt 20000 models/stories.bin --vocab 2048 --d-model 256 --layers 4 --heads 8 --seq-len 128 --gpu
```

Leave out `--gpu` to train on the CPU. If training stops, run the same command again with `--resume`.

Running the program with no arguments lists every option.

## Write stories

```sh
./build/release/tinyllm.exe generate models/stories.bin 3 0.7 "Once upon a time"
```

That asks for 3 stories at temperature 0.7. Lower temperatures are safer and more repetitive, higher ones more surprising.

## Tests

```sh
make test     # all tests
make check    # the same tests with AddressSanitizer and UBSan (needs MSYS2's CLANG64 tools)
```

They cover the matrix code, tokenizer, model, gradients, optimizer, checkpoints and data loading. The GPU test compares GPU training steps with the CPU's.

## Limits

- It only learns to continue text, and its world is children's stories. It doesn't answer questions or follow instructions.
- Generating text runs on the CPU.
- The build has only been set up for Windows.
- The tokenizer works best on English. Other alphabets take 2 to 4 tokens per character.

## License

[GPL-3.0](LICENSE)
