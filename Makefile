
CXX = g++
BASEFLAGS = -std=c++20 -Wall -Wextra -Isrc -MMD -MP
# Fully static: bake g++'s runtime (libstdc++, libgcc, winpthread for threads)
# into each .exe so older DLLs earlier on PATH (e.g. Git for Windows' mingw64)
# can't be picked up at run time.
GCC_STATIC = -static

# Build mode: debug (default), release, profile, or check. Each gets its own folder.
MODE ?= debug
ifeq ($(MODE),release)
    # -march=native: use every instruction this CPU has (AVX2 etc.); the exe may not run on older CPUs.
    CXXFLAGS = $(BASEFLAGS) -O3 -march=native -DNDEBUG -fopenmp $(GCC_STATIC)
else ifeq ($(MODE),profile)
    # Release speed plus the PROF_SCOPE timers (see src/profile.h).
    CXXFLAGS = $(BASEFLAGS) -O3 -march=native -DNDEBUG -DNUCLEUS_PROFILE -fopenmp $(GCC_STATIC)
else ifeq ($(MODE),check)
    # MinGW g++ has no sanitizer runtime, so check mode uses MSYS2 CLANG64's clang++.
    CLANG_BIN ?= /c/msys64/clang64/bin
    CXX = $(CLANG_BIN)/clang++
    CXXFLAGS = $(BASEFLAGS) -O1 -g -fno-omit-frame-pointer \
               -fsanitize=address,undefined \
               -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG \
               -fopenmp
    # -fopenmp needs CLANG64's llvm-openmp package (libomp).
    # The sanitizer runtime DLLs live next to clang++.
    RUN = PATH="$(CLANG_BIN):$$PATH"
else
    CXXFLAGS = $(BASEFLAGS) -O0 -g -fopenmp $(GCC_STATIC)
endif

BUILD = build/$(MODE)
TARGET = $(BUILD)/tinyllm.exe
SRC = $(wildcard src/*.cpp)
OBJ = $(patsubst src/%.cpp,$(BUILD)/%.o,$(SRC))

TEST_SRC = $(wildcard tests/*.cpp)
TEST_BINS = $(patsubst tests/%.cpp,$(BUILD)/%.exe,$(TEST_SRC))
LIB_OBJ = $(filter-out $(BUILD)/main.o,$(OBJ))

.PHONY: all run test release check train generate profile clean

all: $(TARGET)

# src/gpu.cpp uses OpenCL through Windows' OpenCL.dll (any GPU driver
# provides it). -l: names the import library exactly, since -static would
# otherwise refuse a DLL import. Needs MSYS2's opencl-headers and opencl-icd.
LIBS = -l:libOpenCL.dll.a

$(TARGET): $(OBJ)
	$(CXX) $(CXXFLAGS) $(OBJ) $(LIBS) -o $(TARGET)

$(BUILD)/%.o: src/%.cpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET) $(ARGS)

# Builds and runs every tests/*.cpp; stops at the first failing one.
test: $(TEST_BINS)
	for t in $(TEST_BINS); do $(RUN) ./$$t || exit 1; done

$(BUILD)/%.exe: tests/%.cpp $(LIB_OBJ)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJ) $(LIBS) -o $@

# Optimized build of the program
release:
	$(MAKE) MODE=release all

# Build the optimized program, then train or generate. Extra options go in
# ARGS, e.g.  make train ARGS="data/names.txt 5000"
train: release
	./build/release/tinyllm.exe train $(ARGS)

generate: release
	./build/release/tinyllm.exe generate $(ARGS)

# Per-function timing at a chosen model size (defaults: 256 4 128 8 2048), e.g.
#   make profile ARGS="512 6 256 8 4096"    (d_model layers seq_len heads vocab)
profile:
	$(MAKE) MODE=profile build/profile/profile.exe
	./build/profile/profile.exe $(ARGS)

build/profile/profile.exe: bench/profile.cpp $(LIB_OBJ)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJ) $(LIBS) -o $@

# Tests with undefined-behavior and std-library bounds checks
check:
	$(MAKE) MODE=check test

clean:
	rm -rf build

# Rebuild .o files when a header they include changes
-include $(OBJ:.o=.d) $(TEST_BINS:.exe=.d) $(BUILD)/profile.d
