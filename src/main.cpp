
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


    Matrix G = scale(A, 3.0);

    std::cout << "\nA * 3:\n";
    G.print();


    Matrix v1(3, 1);
    v1(0, 0) = 1;
    v1(1, 0) = 2;
    v1(2, 0) = 3;

    Matrix v2(3, 1);
    v2(0, 0) = 4;
    v2(1, 0) = 5;
    v2(2, 0) = 6;
    std::cout << "Vector v1:\n";

    v1.print();
    std::cout << "Vector v2:\n";

    v2.print();

    double result = dot(v1, v2);

    std::cout << "\nDot product: " << result << '\n';

    Matrix logits(3, 1);
    logits(0, 0) = 2.0;
    logits(1, 0) = 1.0;
    logits(2, 0) = 0.0;

    Matrix probabilities = softmax(logits);

    std::cout << "\nSoftmax:\n";
    probabilities.print();

    Matrix X(2, 3);

    X(0, 0) = -3;
    X(0, 1) = 2;
    X(0, 2) = -1;

    X(1, 0) = 4;
    X(1, 1) = -5;
    X(1, 2) = 6;

    Matrix activated = relu(X);

    std::cout << "\nReLU:\n";
    activated.print();


    Matrix sub_A(2, 2);
    sub_A(0, 0) = 5;
    sub_A(0, 1) = 8;
    sub_A(1, 0) = 10;
    sub_A(1, 1) = 12;

    Matrix sub_B(2, 2);
    sub_B(0, 0) = 2;
    sub_B(0, 1) = 3;
    sub_B(1, 0) = 4;
    sub_B(1, 1) = 7;

    Matrix sub_result = subtract(sub_A, sub_B);

    std::cout << "\nA - B:\n";
    sub_result.print();

    Matrix input(2, 3);

    input(0, 0) = 1;
    input(0, 1) = 2;
    input(0, 2) = 3;

    input(1, 0) = 4;
    input(1, 1) = 5;
    input(1, 2) = 6;

    Matrix bias(1, 3);

    bias(0, 0) = 10;
    bias(0, 1) = 20;
    bias(0, 2) = 30;

    Matrix output = add_bias(input, bias);

    std::cout << "\nBias addition:\n";
    output.print();

    Matrix linear_input(2, 2);

    linear_input(0, 0) = 1;
    linear_input(0, 1) = 2;
    linear_input(1, 0) = 3;
    linear_input(1, 1) = 4;

    Matrix linear_weights(2, 2);

    linear_weights(0, 0) = 2;
    linear_weights(0, 1) = 1;
    linear_weights(1, 0) = 1;
    linear_weights(1, 1) = 3;

    Matrix linear_bias(1, 2);

    linear_bias(0, 0) = 1;
    linear_bias(0, 1) = 2;

    Matrix linear_output = linear(
        linear_input,
        linear_weights,
        linear_bias
    );

    std::cout << "\nLinear layer:\n";
    linear_output.print();

    return 0;
}


