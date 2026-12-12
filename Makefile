
CXX = g++
BASEFLAGS = -std=c++20 -Wall -Wextra -Isrc -MMD -MP

# Build mode: debug (default), release, or check. Each gets its own folder.
MODE ?= debug
ifeq ($(MODE),release)
    CXXFLAGS = $(BASEFLAGS) -O2 -DNDEBUG
else ifeq ($(MODE),check)
    # MinGW g++ has no sanitizer runtime, so check mode uses MSYS2 CLANG64's clang++.
    CLANG_BIN ?= /c/msys64/clang64/bin
    CXX = $(CLANG_BIN)/clang++
    CXXFLAGS = $(BASEFLAGS) -O1 -g -fno-omit-frame-pointer \
               -fsanitize=address,undefined \
               -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG
    # The sanitizer runtime DLLs live next to clang++.
    RUN = PATH="$(CLANG_BIN):$$PATH"
else
    CXXFLAGS = $(BASEFLAGS) -O0 -g
endif

BUILD = build/$(MODE)
TARGET = $(BUILD)/tinyllm.exe
SRC = $(wildcard src/*.cpp)
OBJ = $(patsubst src/%.cpp,$(BUILD)/%.o,$(SRC))

TEST_TARGET = $(BUILD)/test_matrix.exe
LIB_OBJ = $(filter-out $(BUILD)/main.o,$(OBJ))

.PHONY: all run test release check clean

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CXX) $(CXXFLAGS) $(OBJ) -o $(TARGET)

$(BUILD)/%.o: src/%.cpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET)

test: $(TEST_TARGET)
	$(RUN) ./$(TEST_TARGET)

$(TEST_TARGET): tests/test_matrix.cpp $(LIB_OBJ)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJ) -o $@

# Optimized build of the program
release:
	$(MAKE) MODE=release all

# Tests with undefined-behavior and std-library bounds checks
check:
	$(MAKE) MODE=check test

clean:
	rm -rf build

# Rebuild .o files when a header they include changes
-include $(OBJ:.o=.d) $(TEST_TARGET:.exe=.d)
