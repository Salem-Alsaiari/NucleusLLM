
#include "matrix.h"
#include "profile.h"

#include <iostream>
#include <stdexcept>
#include <limits>
#include <cmath>
#include <algorithm>
#include <string>
#include <cassert>

// "2x3" for error messages
static std::string shape(const Matrix& M) {
    return std::to_string(M.rows()) + "x" + std::to_string(M.cols());
}

static void require_same_shape(const Matrix& A, const Matrix& B,
                               const char* op) {
    if (A.rows() != B.rows() || A.cols() != B.cols()) {
        throw std::invalid_argument(
            std::string(op) + ": shapes must match, got " +
            shape(A) + " and " + shape(B) + "."
        );
    }
}

// Constructor
Matrix::Matrix(std::size_t rows, std::size_t cols,
               double initial_value)
    : rows_(rows), cols_(cols) {

    if (rows == 0 || cols == 0) {
        throw std::invalid_argument(
            "Matrix dimensions must be positive."
        );
    }

    if (rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw std::length_error("Matrix dimensions are too large.");
    }

    data_.assign(rows * cols, initial_value);
}

Matrix::Matrix(std::initializer_list<std::initializer_list<double>> values)
    : Matrix(values.size(), values.size() ? values.begin()->size() : 0) {

    std::size_t i = 0;
    for (const auto& row : values) {
        if (row.size() != cols_) {
            throw std::invalid_argument(
                "All rows must have the same length: row 0 has " +
                std::to_string(cols_) + ", row " + std::to_string(i) +
                " has " + std::to_string(row.size()) + "."
            );
        }
        std::copy(row.begin(), row.end(), data_.begin() + i * cols_);
        i++;
    }
}

Matrix Matrix::random(std::size_t rows, std::size_t cols,
                      std::mt19937& rng, double stddev) {
    Matrix result(rows, cols);
    std::normal_distribution<double> dist(0.0, stddev);
    for (Scalar& x : result.data_) x = static_cast<Scalar>(dist(rng));
    return result;
}

Matrix& Matrix::operator+=(const Matrix& other) {
    require_same_shape(*this, other, "operator+=");
    #pragma omp parallel for if (data_.size() >= PARALLEL_MIN)
    for (std::size_t i = 0; i < data_.size(); i++) data_[i] += other.data_[i];
    return *this;
}

Matrix& Matrix::operator-=(const Matrix& other) {
    require_same_shape(*this, other, "operator-=");
    for (std::size_t i = 0; i < data_.size(); i++) data_[i] -= other.data_[i];
    return *this;
}

Matrix operator+(const Matrix& A, const Matrix& B) {
    return add(A, B);
}

Matrix operator-(const Matrix& A, const Matrix& B) {
    return subtract(A, B);
}

// Get dimensions
std::size_t Matrix::rows() const {
    return rows_;
}

std::size_t Matrix::cols() const {
    return cols_;
}

// Access element (modifiable)
Scalar& Matrix::operator()(std::size_t row,
                           std::size_t col) {

    if (row >= rows_ || col >= cols_) {
        throw std::out_of_range("Matrix index out of range.");
    }

    return data_[row * cols_ + col];
}

// Access element (read-only)
const Scalar& Matrix::operator()(std::size_t row,
                                 std::size_t col) const {

    if (row >= rows_ || col >= cols_) {
        throw std::out_of_range("Matrix index out of range.");
    }

    return data_[row * cols_ + col];
}

Scalar* Matrix::data() {
    return data_.data();
}

const Scalar* Matrix::data() const {
    return data_.data();
}

// Print matrix
void Matrix::print() const {

    for (std::size_t i = 0; i < rows_; i++) {

        for (std::size_t j = 0; j < cols_; j++) {
            std::cout << (*this)(i, j) << "\t";
        }

        std::cout << '\n';
    }
}

// Matrix addition
Matrix add(const Matrix& A, const Matrix& B) {

    require_same_shape(A, B, "add");

    Matrix result(A.rows(), A.cols());

    #pragma omp parallel for if (A.rows() * A.cols() >= PARALLEL_MIN)
    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {

            result(i, j) = A(i, j) + B(i, j);
        }
    }

    return result;
}

Matrix hadamard(const Matrix& A, const Matrix& B) {
    require_same_shape(A, B, "hadamard");

    Matrix result(A.rows(), A.cols());

    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {
            result(i, j) = A(i, j) * B(i, j);
        }
    }

    return result;
}


// Matrix transpose
Matrix transpose(const Matrix& A) {
    PROF_SCOPE("transpose");

    Matrix result(A.cols(), A.rows());

    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {

            result(j, i) = A(i, j);
        }
    }

    return result;
}

// C += A B for row-major B (inner x m) and C (n x m). A is read as
// A(i, k) = a[i * a_row_step + k * a_col_step], so the same code handles a
// normal A (steps inner, 1) and a transposed one (steps 1, n) without copying.
//
// Register blocking: the result is computed in 6 x 16 tiles. A tile's 96 sums
// stay in CPU registers for the whole k loop; each step loads 16 numbers of B
// once and uses them for all 6 rows, and 6 numbers of A, each used for all 16
// columns. Every C(i, j) still adds its k terms in order 0, 1, 2, ..., so
// results are identical to the plain i-k-j loop.

// One ROWS x 16 tile of c += a * b, kept in registers for the whole k loop.
// ROWS is a template argument so the compiler fully unrolls the tile into
// ROWS x 2 AVX accumulators.
template <std::size_t ROWS>
static inline void gemm_tile(const Scalar* a, std::size_t a_row_step, std::size_t a_col_step,
                             const Scalar* b, Scalar* c, std::size_t inner, std::size_t m) {
    constexpr std::size_t COLS = 16;  // two AVX registers of floats
    Scalar acc[ROWS][COLS] = {};
    for (std::size_t k = 0; k < inner; k++) {
        const Scalar* b_row = b + k * m;
        for (std::size_t r = 0; r < ROWS; r++) {
            const Scalar av = a[r * a_row_step + k * a_col_step];
            for (std::size_t col = 0; col < COLS; col++) acc[r][col] += av * b_row[col];
        }
    }
    for (std::size_t r = 0; r < ROWS; r++) {
        for (std::size_t col = 0; col < COLS; col++) c[r * m + col] += acc[r][col];
    }
}

static void gemm_kernel(const Scalar* a, std::size_t a_row_step, std::size_t a_col_step,
                        const Scalar* b, Scalar* c,
                        std::size_t n, std::size_t inner, std::size_t m) {
    // 6 x 16 = 12 accumulator registers of the 16 AVX2 has, leaving room for
    // the two b loads and the a broadcast. Each k step does 12 FMAs for 8
    // loads; 4 x 16 did 8 FMAs for 6, and 8 x 8 would do 8 for 9 (load-bound).
    constexpr std::size_t ROWS = 6;
    constexpr std::size_t COLS = 16;
    const std::size_t m_tiled = m - m % COLS;

    // Each strip of ROWS result rows is independent, so strips can go to
    // different threads. Only worth it for big multiplies: starting the
    // threads costs a few microseconds. Inside another parallel loop (e.g.
    // the per-head attention loop) OpenMP runs this serially by default.
    const std::ptrdiff_t strips = static_cast<std::ptrdiff_t>((n + ROWS - 1) / ROWS);
    const bool big = static_cast<double>(n) * inner * m > 2e6;
    #pragma omp parallel for if (big)
    for (std::ptrdiff_t strip = 0; strip < strips; strip++) {
        const std::size_t i = static_cast<std::size_t>(strip) * ROWS;
        const std::size_t rows = std::min(ROWS, n - i);
        const Scalar* a_i = a + i * a_row_step;
        Scalar* c_i = c + i * m;
        for (std::size_t j = 0; j < m_tiled; j += COLS) {
            switch (rows) {  // leftover rows still get a register tile
                case 6: gemm_tile<6>(a_i, a_row_step, a_col_step, b + j, c_i + j, inner, m); break;
                case 5: gemm_tile<5>(a_i, a_row_step, a_col_step, b + j, c_i + j, inner, m); break;
                case 4: gemm_tile<4>(a_i, a_row_step, a_col_step, b + j, c_i + j, inner, m); break;
                case 3: gemm_tile<3>(a_i, a_row_step, a_col_step, b + j, c_i + j, inner, m); break;
                case 2: gemm_tile<2>(a_i, a_row_step, a_col_step, b + j, c_i + j, inner, m); break;
                default: gemm_tile<1>(a_i, a_row_step, a_col_step, b + j, c_i + j, inner, m); break;
            }
        }
        // Right edge (m not a multiple of 16): plain i-k-j loop.
        for (std::size_t r = 0; r < rows; r++) {
            Scalar* c_row = c_i + r * m;
            for (std::size_t k = 0; k < inner; k++) {
                const Scalar av = a_i[r * a_row_step + k * a_col_step];
                const Scalar* b_row = b + k * m;
                for (std::size_t j = m_tiled; j < m; j++) c_row[j] += av * b_row[j];
            }
        }
    }
}

// Matrix multiplication
Matrix multiply(const Matrix& A, const Matrix& B) {
    PROF_SCOPE("multiply");

    if (A.cols() != B.rows()) {
        throw std::invalid_argument(
            "multiply: A's columns must equal B's rows, got " +
            shape(A) + " and " + shape(B) + "."
        );
    }

    // Unchecked pointers are safe in the kernel: the shape check above plus
    // its loop limits keep every index in range.
    Matrix result(A.rows(), B.cols());
    gemm_kernel(A.data(), A.cols(), 1, B.data(), result.data(),
                A.rows(), A.cols(), B.cols());
    return result;
}

Matrix multiply_at(const Matrix& A, const Matrix& B) {
    PROF_SCOPE("multiply_at");
    if (A.rows() != B.rows()) {
        throw std::invalid_argument(
            "multiply_at: A and B must have the same number of rows, got " +
            shape(A) + " and " + shape(B) + "."
        );
    }

    // result = A^T B, where A is inner x n: A^T(i, k) = A(k, i) sits at
    // k * n + i, so the steps are 1 (rows of A^T) and n (columns of A^T).
    Matrix result(A.cols(), B.cols());
    gemm_kernel(A.data(), 1, A.cols(), B.data(), result.data(),
                A.cols(), A.rows(), B.cols());
    return result;
}

Matrix multiply_bt(const Matrix& A, const Matrix& B) {
    PROF_SCOPE("multiply_bt");
    if (A.cols() != B.cols()) {
        throw std::invalid_argument(
            "multiply_bt: A and B must have the same number of columns, got " +
            shape(A) + " and " + shape(B) + "."
        );
    }

    // result = A B^T. The kernel needs its B rows contiguous, so first copy B
    // into transposed order ("packing", as math libraries call it). That's
    // a small cost next to the multiply itself.
    const std::size_t inner = A.cols();
    const std::size_t m = B.rows();
    const Scalar* b = B.data();
    // Copied in 16 x 16 blocks: a plain row-by-row transpose jumps a whole
    // row ahead on every write, which misses the cache; within a block both
    // the reads and the writes stay in a small patch of memory.
    constexpr std::size_t BLOCK = 16;
    std::vector<Scalar> packed(inner * m);
    for (std::size_t j0 = 0; j0 < m; j0 += BLOCK) {
        const std::size_t j1 = std::min(j0 + BLOCK, m);
        for (std::size_t k0 = 0; k0 < inner; k0 += BLOCK) {
            const std::size_t k1 = std::min(k0 + BLOCK, inner);
            for (std::size_t j = j0; j < j1; j++) {
                for (std::size_t k = k0; k < k1; k++) packed[k * m + j] = b[j * inner + k];
            }
        }
    }

    Matrix result(A.rows(), m);
    gemm_kernel(A.data(), inner, 1, packed.data(), result.data(), A.rows(), inner, m);
    return result;
}

Matrix scale(const Matrix& A, double scalar) {
    Matrix result(A.rows(), A.cols());

    #pragma omp parallel for if (A.rows() * A.cols() >= PARALLEL_MIN)
    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {
            result(i, j) = A(i, j) * scalar;
        }
    }

    return result;
}

double dot(const Matrix& A, const Matrix& B) {
    if (A.cols() != 1 || B.cols() != 1) {
        throw std::invalid_argument(
            "dot: requires column vectors (Nx1), got " +
            shape(A) + " and " + shape(B) + "."
        );
    }

    if (A.rows() != B.rows()) {
        throw std::invalid_argument(
            "dot: vectors must have the same length, got " +
            shape(A) + " and " + shape(B) + "."
        );
    }

    double result = 0.0;

    for (std::size_t i = 0; i < A.rows(); i++) {
        result += A(i, 0) * B(i, 0);
    }

    return result;
}

Matrix softmax(const Matrix& A) {
    if (A.cols() != 1) {
        throw std::invalid_argument(
            "softmax: requires a column vector (Nx1), got " +
            shape(A) + "."
        );
    }

    // Find the maximum value.
    double max_value = A(0, 0);

    for (std::size_t i = 1; i < A.rows(); i++) {
        max_value = std::max<double>(max_value, A(i, 0));
    }

    // Calculate exponentials and their sum.
    Matrix result(A.rows(), 1);
    double sum = 0.0;

    for (std::size_t i = 0; i < A.rows(); i++) {
        result(i, 0) = std::exp(A(i, 0) - max_value);
        sum += result(i, 0);
    }

    // Normalize into probabilities.
    for (std::size_t i = 0; i < A.rows(); i++) {
        result(i, 0) /= sum;
    }

    return result;
}

Matrix softmax_rows(const Matrix& A) {
    PROF_SCOPE("softmax_rows");
    Matrix result(A.rows(), A.cols());

    #pragma omp parallel for if (A.rows() * A.cols() >= PARALLEL_MIN)
    for (std::size_t i = 0; i < A.rows(); i++) {
        // Subtract the row max so exp() can't overflow.
        double max_value = A(i, 0);
        for (std::size_t j = 1; j < A.cols(); j++) {
            max_value = std::max<double>(max_value, A(i, j));
        }

        double sum = 0.0;
        for (std::size_t j = 0; j < A.cols(); j++) {
            result(i, j) = std::exp(A(i, j) - max_value);
            sum += result(i, j);
        }

        for (std::size_t j = 0; j < A.cols(); j++) {
            result(i, j) /= sum;
        }
    }

    return result;
}

Matrix causal_mask(const Matrix& scores) {
    if (scores.rows() != scores.cols()) {
        throw std::invalid_argument(
            "causal_mask: scores must be square, got " + shape(scores) + "."
        );
    }

    Matrix result = scores;

    for (std::size_t i = 0; i < result.rows(); i++) {
        for (std::size_t j = i + 1; j < result.cols(); j++) {
            result(i, j) = -std::numeric_limits<Scalar>::infinity();
        }
    }

    return result;
}

Matrix relu(const Matrix& A) {
    Matrix result(A.rows(), A.cols());

    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {
            result(i, j) = std::max(Scalar(0), A(i, j));
        }
    }

    return result;
}

Matrix gelu(const Matrix& A) {
    PROF_SCOPE("gelu");
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // Float math on the raw arrays: tanh is the cost, and float tanh is cheaper.
    const Scalar k = static_cast<Scalar>(std::sqrt(2.0 / 3.14159265358979323846));
    const Scalar c = static_cast<Scalar>(0.044715);
    Matrix result(A.rows(), A.cols());
    const Scalar* in = A.data();
    Scalar* out = result.data();
    const std::size_t n = A.rows() * A.cols();

    #pragma omp parallel for if (n >= PARALLEL_MIN)
    for (std::size_t e = 0; e < n; e++) {
        const Scalar x = in[e];
        out[e] = Scalar(0.5) * x * (1 + std::tanh(k * (x + c * x * x * x)));
    }

    return result;
}

Matrix layer_norm(const Matrix& A, const Matrix& gamma,
                  const Matrix& beta, double eps) {
    PROF_SCOPE("layer_norm");
    if (gamma.rows() != 1 || gamma.cols() != A.cols() ||
        beta.rows() != 1 || beta.cols() != A.cols()) {
        throw std::invalid_argument(
            "layer_norm: gamma and beta must be 1x" + std::to_string(A.cols()) +
            ", got " + shape(gamma) + " and " + shape(beta) + "."
        );
    }

    Matrix result(A.rows(), A.cols());
    const double n = static_cast<double>(A.cols());

    #pragma omp parallel for if (A.rows() * A.cols() >= PARALLEL_MIN)
    for (std::size_t i = 0; i < A.rows(); i++) {
        double mean = 0.0;
        for (std::size_t j = 0; j < A.cols(); j++) mean += A(i, j);
        mean /= n;

        // Population variance (divide by n, not n - 1), as in GPT models.
        double var = 0.0;
        for (std::size_t j = 0; j < A.cols(); j++) {
            double d = A(i, j) - mean;
            var += d * d;
        }
        var /= n;

        // eps keeps this finite when every value in the row is equal.
        double inv_std = 1.0 / std::sqrt(var + eps);
        for (std::size_t j = 0; j < A.cols(); j++) {
            result(i, j) = (A(i, j) - mean) * inv_std * gamma(0, j) + beta(0, j);
        }
    }

    return result;
}

Matrix subtract(const Matrix& A, const Matrix& B) {
    require_same_shape(A, B, "subtract");

    Matrix result(A.rows(), A.cols());

    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {
            result(i, j) = A(i, j) - B(i, j);
        }
    }

    return result;
}

Matrix add_bias(const Matrix& A, const Matrix& bias) {
    PROF_SCOPE("add_bias");
    if (bias.rows() != 1 || bias.cols() != A.cols()) {
        throw std::invalid_argument(
            "add_bias: bias must be 1x" + std::to_string(A.cols()) +
            ", got " + shape(bias) + "."
        );
    }

    Matrix result(A.rows(), A.cols());

    #pragma omp parallel for if (A.rows() * A.cols() >= PARALLEL_MIN)
    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {
            result(i, j) = A(i, j) + bias(0, j);
        }
    }

    return result;
}

Matrix linear(
    const Matrix& input,
    const Matrix& weights,
    const Matrix& bias
) {
    PROF_SCOPE("linear");
    Matrix weighted = multiply(input, weights);

    Matrix output = add_bias(weighted, bias);

    return output;
}

Matrix embed(const Matrix& table, const std::vector<std::size_t>& ids) {
    if (ids.empty()) {
        throw std::invalid_argument("embed: ids must not be empty.");
    }

    Matrix result(ids.size(), table.cols());

    for (std::size_t k = 0; k < ids.size(); k++) {
        if (ids[k] >= table.rows()) {
            throw std::out_of_range(
                "embed: id " + std::to_string(ids[k]) + " at position " +
                std::to_string(k) + " is out of range for a " +
                shape(table) + " table."
            );
        }
        for (std::size_t j = 0; j < table.cols(); j++) {
            result(k, j) = table(ids[k], j);
        }
    }

    return result;
}

Matrix slice_rows(const Matrix& A, std::size_t start, std::size_t count) {
    if (count == 0 || start > A.rows() || count > A.rows() - start) {
        throw std::out_of_range(
            "slice_rows: rows " + std::to_string(start) + ".." +
            std::to_string(start + count) + " (count " + std::to_string(count) +
            ") do not fit in a " + shape(A) + " matrix."
        );
    }

    Matrix result(count, A.cols());

    for (std::size_t i = 0; i < count; i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {
            result(i, j) = A(start + i, j);
        }
    }

    return result;
}

Matrix slice_cols(const Matrix& A, std::size_t start, std::size_t count) {
    if (count == 0 || start > A.cols() || count > A.cols() - start) {
        throw std::out_of_range(
            "slice_cols: columns " + std::to_string(start) + ".." +
            std::to_string(start + count) + " (count " + std::to_string(count) +
            ") do not fit in a " + shape(A) + " matrix."
        );
    }

    Matrix result(A.rows(), count);

    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < count; j++) {
            result(i, j) = A(i, start + j);
        }
    }

    return result;
}

Matrix slice_block(const Matrix& A, std::size_t row, std::size_t rows,
                   std::size_t col, std::size_t cols) {
    if (rows == 0 || cols == 0 || row > A.rows() || rows > A.rows() - row ||
        col > A.cols() || cols > A.cols() - col) {
        throw std::out_of_range(
            "slice_block: a " + std::to_string(rows) + "x" + std::to_string(cols) +
            " block at (" + std::to_string(row) + ", " + std::to_string(col) +
            ") does not fit in a " + shape(A) + " matrix."
        );
    }
    Matrix result(rows, cols);
    for (std::size_t i = 0; i < rows; i++) {
        const Scalar* from = A.data() + (row + i) * A.cols() + col;
        std::copy(from, from + cols, result.data() + i * cols);
    }
    return result;
}

void paste_block(Matrix& dst, const Matrix& src, std::size_t row, std::size_t col) {
    if (row > dst.rows() || src.rows() > dst.rows() - row ||
        col > dst.cols() || src.cols() > dst.cols() - col) {
        throw std::out_of_range(
            "paste_block: a " + shape(src) + " block at (" + std::to_string(row) +
            ", " + std::to_string(col) + ") does not fit in a " + shape(dst) + " matrix."
        );
    }
    for (std::size_t i = 0; i < src.rows(); i++) {
        const Scalar* from = src.data() + i * src.cols();
        std::copy(from, from + src.cols(), dst.data() + (row + i) * dst.cols() + col);
    }
}

Matrix concat_cols(const std::vector<Matrix>& parts) {
    if (parts.empty()) {
        throw std::invalid_argument("concat_cols: needs at least one matrix.");
    }

    std::size_t total_cols = 0;
    for (const Matrix& part : parts) {
        if (part.rows() != parts[0].rows()) {
            throw std::invalid_argument(
                "concat_cols: all parts must have the same rows, got " +
                shape(parts[0]) + " and " + shape(part) + "."
            );
        }
        total_cols += part.cols();
    }

    Matrix result(parts[0].rows(), total_cols);

    std::size_t offset = 0;
    for (const Matrix& part : parts) {
        for (std::size_t i = 0; i < part.rows(); i++) {
            for (std::size_t j = 0; j < part.cols(); j++) {
                result(i, offset + j) = part(i, j);
            }
        }
        offset += part.cols();
    }

    return result;
}
