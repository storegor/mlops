#include "CholeskyDecomposition.h"

std::vector<std::vector<double>> CholeskyDecomposition::decompose(
    const std::vector<std::vector<double>>& matrix) {
    
    size_t n = matrix.size();
    
    if (n == 0) {
        throw std::invalid_argument("Matrix cannot be empty");
    }
    
    for (size_t i = 0; i < n; ++i) {
        if (matrix[i].size() != n) {
            throw std::invalid_argument("Matrix must be square");
        }
    }
    
    std::vector<std::vector<double>> L(n, std::vector<double>(n, 0.0));
    
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double sum = 0.0;
            
            if (i == j) {
                for (size_t k = 0; k < j; ++k) {
                    sum += L[j][k] * L[j][k];
                }
                double val = matrix[j][j] - sum;
                if (val <= 0) {
                    throw std::invalid_argument("Matrix is not positive definite");
                }
                L[j][j] = std::sqrt(val);
            } else {
                for (size_t k = 0; k < j; ++k) {
                    sum += L[i][k] * L[j][k];
                }
                if (L[j][j] == 0) {
                    throw std::invalid_argument("Division by zero in decomposition");
                }
                L[i][j] = (matrix[i][j] - sum) / L[j][j];
            }
        }
    }
    
    return L;
}

std::vector<double> CholeskyDecomposition::solve(
    const std::vector<std::vector<double>>& L,
    const std::vector<double>& b) {
    
    size_t n = L.size();
    
    if (b.size() != n) {
        throw std::invalid_argument("Vector size must match matrix dimension");
    }
    
    std::vector<double> y(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < i; ++j) {
            sum += L[i][j] * y[j];
        }
        y[i] = (b[i] - sum) / L[i][i];
    }
    
    std::vector<double> x(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double sum = 0.0;
        for (size_t j = i + 1; j < n; ++j) {
            sum += L[j][i] * x[j];
        }
        x[i] = (y[i] - sum) / L[i][i];
    }
    
    return x;
}

double CholeskyDecomposition::determinant(const std::vector<std::vector<double>>& L) {
    double det = 1.0;
    for (size_t i = 0; i < L.size(); ++i) {
        det *= L[i][i];
    }
    return det * det;
}

