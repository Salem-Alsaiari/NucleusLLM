
#include <iostream>
#include "matrix.h"

int main() {

    // Create matrix A
    Matrix A(2, 3);

    A(0, 0) = 1;
    A(0, 1) = 2;
    A(0, 2) = 3;

    A(1, 0) = 4;
    A(1, 1) = 5;
    A(1, 2) = 6;

    // Create matrix B
    Matrix B(3, 2);

    B(0, 0) = 7;
    B(0, 1) = 8;

    B(1, 0) = 9;
    B(1, 1) = 10;

    B(2, 0) = 11;
    B(2, 1) = 12;

    // Print A
    std::cout << "Matrix A:\n";
    A.print();

    // Print B
    std::cout << "\nMatrix B:\n";
    B.print();

    // Matrix multiplication
    Matrix C = multiply(A, B);

    std::cout << "\nA * B:\n";
    C.print();

    // Matrix transpose
    Matrix AT = transpose(A);

    std::cout << "\nTranspose of A:\n";
    AT.print();

    // Matrix addition
    Matrix D(2, 3);

    D(0, 0) = 10;
    D(0, 1) = 20;
    D(0, 2) = 30;

    D(1, 0) = 40;
    D(1, 1) = 50;
    D(1, 2) = 60;

    Matrix E = add(A, D);

    std::cout << "\nA + D:\n";
    E.print();

    Matrix F = hadamard(A, D);

    std::cout << "\nA Hadamard D:\n";
    F.print();

    return 0;
}
