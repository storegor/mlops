#ifndef CHOLESKY_DECOMPOSITION_H
#define CHOLESKY_DECOMPOSITION_H

#include <vector>
#include <cmath>
#include <stdexcept>

class CholeskyDecomposition {
public:
    static std::vector<std::vector<double>> decompose(const std::vector<std::vector<double>>& matrix);
    
    static std::vector<double> solve(const std::vector<std::vector<double>>& L, 
                                     const std::vector<double>& b);
    
    static double determinant(const std::vector<std::vector<double>>& L);
};

#endif

