
#ifndef MATRIX_H
#define MATRIX_H

#include <cstddef>
#include <vector>
#include <iosfwd>

class Matrix {
private:
    std::size_t rows_;
    std::size_t cols_;
    std::vector<double> data_;

public:
    // Constructor
    Matrix(std::size_t rows, std::size_t cols,
           double initial_value = 0.0);

    // Get matrix dimensions
    std::size_t rows() const;
    std::size_t cols() const;

    // Access matrix elements
    double& operator()(std::size_t row, std::size_t col);
    const double& operator()(std::size_t row,
                             std::size_t col) const;

    // Print matrix
    void print() const;
};

// Matrix operations
Matrix add(const Matrix& A, const Matrix& B);

Matrix hadamard(const Matrix& A, const Matrix& B);

Matrix scale(const Matrix& A, double scalar);

Matrix transpose(const Matrix& A);

Matrix multiply(const Matrix& A, const Matrix& B);

double dot(const Matrix& A, const Matrix& B);

Matrix softmax(const Matrix& A);

Matrix relu(const Matrix& A);

Matrix subtract(const Matrix& A, const Matrix& B);

Matrix add_bias(const Matrix& A, const Matrix& bias);

Matrix linear(
    const Matrix& input,
    const Matrix& weights,
    const Matrix& bias
);

#endif
