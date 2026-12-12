
CXX = g++
CXXFLAGS = -std=c++20 -Wall -Wextra -O0 -g -Isrc

TARGET = build/tinyllm.exe
SRC = $(wildcard src/*.cpp)
OBJ = $(patsubst src/%.cpp,build/%.o,$(SRC))

TEST_TARGET = build/test_matrix.exe
LIB_OBJ = $(filter-out build/main.o,$(OBJ))

.PHONY: all run test clean

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CXX) $(CXXFLAGS) $(OBJ) -o $(TARGET)

build/%.o: src/%.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET)

test: $(TEST_TARGET)
	./$(TEST_TARGET)

$(TEST_TARGET): tests/test_matrix.cpp $(LIB_OBJ)
	mkdir -p build
	$(CXX) $(CXXFLAGS) $^ -o $@

clean:
	rm -rf build
