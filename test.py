import numpy as np
from scipy.linalg import cholesky as scipy_cholesky
from _cholesky import CholeskyDecomposition

def test_decomposition():
    A = [
        [4.0, 12.0, -16.0],
        [12.0, 37.0, -43.0],
        [-16.0, -43.0, 98.0]
    ]
    
    L = CholeskyDecomposition.decompose(A)
    L_result = np.array(L)
    
    A_np = np.array(A)
    L_scipy = scipy_cholesky(A_np, lower=True)
    
    assert np.allclose(L_result, L_scipy), f"Decomposition mismatch:\nGot:\n{L_result}\nExpected:\n{L_scipy}"
    print("[PASS] Cholesky decomposition test (vs scipy)")

def test_solve():
    A = [
        [4.0, 12.0, -16.0],
        [12.0, 37.0, -43.0],
        [-16.0, -43.0, 98.0]
    ]
    b = [1.0, 2.0, 3.0]
    
    L = CholeskyDecomposition.decompose(A)
    x = CholeskyDecomposition.solve(L, b)
    x_result = np.array(x)
    
    A_np = np.array(A)
    b_np = np.array(b)
    x_np = np.linalg.solve(A_np, b_np)
    
    assert np.allclose(x_result, x_np), f"Solution mismatch:\nGot: {x_result}\nExpected: {x_np}"
    print("[PASS] Linear system solve test (vs numpy)")

def test_determinant():
    A = [
        [4.0, 12.0, -16.0],
        [12.0, 37.0, -43.0],
        [-16.0, -43.0, 98.0]
    ]
    
    L = CholeskyDecomposition.decompose(A)
    det = CholeskyDecomposition.determinant(L)
    
    A_np = np.array(A)
    det_np = np.linalg.det(A_np)
    
    assert np.isclose(det, det_np), f"Determinant mismatch: {det} vs {det_np}"
    print("[PASS] Determinant test (vs numpy)")

def test_large_matrix():
    n = 50
    np.random.seed(42)
    B = np.random.rand(n, n)
    A_np = B @ B.T + np.eye(n)
    A = A_np.tolist()
    
    L = CholeskyDecomposition.decompose(A)
    L_result = np.array(L)
    
    L_scipy = scipy_cholesky(A_np, lower=True)
    
    assert np.allclose(L_result, L_scipy, rtol=1e-10), "Large matrix decomposition mismatch"
    print("[PASS] Large matrix test 50x50 (vs scipy)")

def test_reconstruction():
    A = [
        [25.0, 15.0, -5.0],
        [15.0, 18.0, 0.0],
        [-5.0, 0.0, 11.0]
    ]
    
    L = CholeskyDecomposition.decompose(A)
    L_np = np.array(L)
    
    A_reconstructed = L_np @ L_np.T
    A_np = np.array(A)
    
    assert np.allclose(A_reconstructed, A_np), "L @ L.T != A"
    print("[PASS] Matrix reconstruction test (L @ L.T == A)")

if __name__ == "__main__":
    print("=" * 60)
    print("Cholesky Decomposition: Comparison with NumPy/SciPy")
    print("=" * 60)
    
    test_decomposition()
    test_solve()
    test_determinant()
    test_large_matrix()
    test_reconstruction()
    
    print("=" * 60)
    print("All tests passed!")
