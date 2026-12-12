
#include "matrix.h"

#include <iostream>
#include <stdexcept>
#include <limits>
#include <cmath>
#include <algorithm>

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

// Get dimensions
std::size_t Matrix::rows() const {
    return rows_;
}

std::size_t Matrix::cols() const {
    return cols_;
}

// Access element (modifiable)
double& Matrix::operator()(std::size_t row,
                           std::size_t col) {

    if (row >= rows_ || col >= cols_) {
        throw std::out_of_range("Matrix index out of range.");
    }

    return data_[row * cols_ + col];
}

// Access element (read-only)
const double& Matrix::operator()(std::size_t row,
                                 std::size_t col) const {

    if (row >= rows_ || col >= cols_) {
        throw std::out_of_range("Matrix index out of range.");
    }

    return data_[row * cols_ + col];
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

    if (A.rows() != B.rows() || A.cols() != B.cols()) {
        throw std::invalid_argument(
            "Matrix dimensions must match for addition."
        );
    }

    Matrix result(A.rows(), A.cols());

    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {

            result(i, j) = A(i, j) + B(i, j);
        }
    }

    return result;
}

Matrix hadamard(const Matrix& A, const Matrix& B) {
    if (A.rows() != B.rows() || A.cols() != B.cols()) {
        throw std::invalid_argument(
            "Matrix dimensions must match for Hadamard multiplication."
        );
    }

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

    Matrix result(A.cols(), A.rows());

    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {

            result(j, i) = A(i, j);
        }
    }

    return result;
}

// Matrix multiplication
Matrix multiply(const Matrix& A, const Matrix& B) {

    if (A.cols() != B.rows()) {
        throw std::invalid_argument(
            "Incompatible dimensions for multiplication."
        );
    }

    Matrix result(A.rows(), B.cols());

    for (std::size_t i = 0; i < A.rows(); i++) {

        for (std::size_t j = 0; j < B.cols(); j++) {

            for (std::size_t k = 0; k < A.cols(); k++) {

                result(i, j) += A(i, k) * B(k, j);
            }
        }
    }

    return result;
}

Matrix scale(const Matrix& A, double scalar) {
    Matrix result(A.rows(), A.cols());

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
            "Dot product requires column vectors."
        );
    }

    if (A.rows() != B.rows()) {
        throw std::invalid_argument(
            "Vectors must have the same length."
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
            "Softmax requires a column vector."
        );
    }

    // Find the maximum value.
    double max_value = A(0, 0);

    for (std::size_t i = 1; i < A.rows(); i++) {
        max_value = std::max(max_value, A(i, 0));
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

Matrix relu(const Matrix& A) {
    Matrix result(A.rows(), A.cols());

    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {
            result(i, j) = std::max(0.0, A(i, j));
        }
    }

    return result;
}

Matrix subtract(const Matrix& A, const Matrix& B) {
    if (A.rows() != B.rows() || A.cols() != B.cols()) {
        throw std::invalid_argument(
            "Matrix dimensions must match for subtraction."
        );
    }

    Matrix result(A.rows(), A.cols());

    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {
            result(i, j) = A(i, j) - B(i, j);
        }
    }

    return result;
}

Matrix add_bias(const Matrix& A, const Matrix& bias) {
    if (bias.rows() != 1 || bias.cols() != A.cols()) {
        throw std::invalid_argument(
            "Bias must be a row vector matching the matrix columns."
        );
    }

    Matrix result(A.rows(), A.cols());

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
    Matrix weighted = multiply(input, weights);

    Matrix output = add_bias(weighted, bias);

    return output;
}