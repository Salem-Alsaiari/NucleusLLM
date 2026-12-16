
#ifndef MATRIX_H
#define MATRIX_H

#include <cstddef>
#include <iosfwd>
#include <initializer_list>
#include <random>
#include <vector>

#include "pool.h"

// Element type of every matrix. float halves memory and doubles how many
// numbers one SIMD instruction handles; real LLMs train in float32 or lower.
using Scalar = float;

// Element-wise and row-by-row loops over at least this many numbers run on
// all threads; smaller ones aren't worth starting threads for.
constexpr std::size_t PARALLEL_MIN = 1 << 15;

class Matrix {
private:
    std::size_t rows_;
    std::size_t cols_;
    std::vector<Scalar, PoolAllocator<Scalar>> data_;  // pooled: see pool.h

public:
    // Constructor
    Matrix(std::size_t rows, std::size_t cols,
           double initial_value = 0.0);

    // Build from rows of values: Matrix A = {{1, 2}, {3, 4}};
    Matrix(std::initializer_list<std::initializer_list<double>> values);

    // Random values from a normal distribution (mean 0).
    // Pass the same seeded rng to get the same weights every run.
    static Matrix random(std::size_t rows, std::size_t cols,
                         std::mt19937& rng, double stddev = 0.02);

    // Get matrix dimensions
    std::size_t rows() const;
    std::size_t cols() const;

    // Access matrix elements
    Scalar& operator()(std::size_t row, std::size_t col);
    const Scalar& operator()(std::size_t row,
                             std::size_t col) const;

    // Raw row-major storage, unchecked. For hot loops that have already
    // validated their indexes (e.g. multiply); use operator() everywhere else.
    Scalar* data();
    const Scalar* data() const;

    // Print matrix
    void print() const;

    // In-place addition and subtraction
    Matrix& operator+=(const Matrix& other);
    Matrix& operator-=(const Matrix& other);
};

// Operators (same as add / subtract)
Matrix operator+(const Matrix& A, const Matrix& B);
Matrix operator-(const Matrix& A, const Matrix& B);

// Matrix operations
Matrix add(const Matrix& A, const Matrix& B);

Matrix hadamard(const Matrix& A, const Matrix& B);

Matrix scale(const Matrix& A, double scalar);

Matrix transpose(const Matrix& A);

Matrix multiply(const Matrix& A, const Matrix& B);

// transpose(A) * B and A * transpose(B), without making the transposed copy.
// Backward passes need these all the time (dX = dY W^T, dW = X^T dY).
Matrix multiply_at(const Matrix& A, const Matrix& B);
Matrix multiply_bt(const Matrix& A, const Matrix& B);

double dot(const Matrix& A, const Matrix& B);

Matrix softmax(const Matrix& A);

// Softmax applied to each row separately; every row sums to 1.
Matrix softmax_rows(const Matrix& A);

// Sets every entry above the diagonal to -infinity, so after softmax_rows
// row i only gives weight to columns 0..i. scores must be square.
Matrix causal_mask(const Matrix& scores);

Matrix relu(const Matrix& A);

// GELU activation (tanh approximation, as in GPT-2), element-wise.
Matrix gelu(const Matrix& A);

// Normalizes each row to mean 0 and variance 1, then applies
// gamma (scale) and beta (shift), both 1 x cols.
Matrix layer_norm(const Matrix& A, const Matrix& gamma,
                  const Matrix& beta, double eps = 1e-5);

Matrix subtract(const Matrix& A, const Matrix& B);

Matrix add_bias(const Matrix& A, const Matrix& bias);

// Embedding lookup: row k of the result is row ids[k] of the table.
// table is vocab_size x embedding_dim.
Matrix embed(const Matrix& table, const std::vector<std::size_t>& ids);

// Rows start .. start+count-1 of A.
Matrix slice_rows(const Matrix& A, std::size_t start, std::size_t count);

// Columns start .. start+count-1 of A.
Matrix slice_cols(const Matrix& A, std::size_t start, std::size_t count);

// The block of A at rows row .. row+rows-1, columns col .. col+cols-1.
Matrix slice_block(const Matrix& A, std::size_t row, std::size_t rows,
                   std::size_t col, std::size_t cols);

// Copies src into dst with src's top-left corner at (row, col).
void paste_block(Matrix& dst, const Matrix& src, std::size_t row, std::size_t col);

// Places matrices side by side; all must have the same number of rows.
Matrix concat_cols(const std::vector<Matrix>& parts);

Matrix linear(
    const Matrix& input,
    const Matrix& weights,
    const Matrix& bias
);

#endif
