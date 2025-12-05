# MLOps HW1: Cholesky Decomposition

Python пакет с C++ биндингами (pybind11). Реализован метод Холецкого.

## Сборка

```bash
docker build -t cholesky-hw1 .
```

## Запуск тестов

```bash
docker run cholesky-hw1
```

## Использование

```python
from _cholesky import CholeskyDecomposition

A = [[4.0, 12.0, -16.0],
     [12.0, 37.0, -43.0],
     [-16.0, -43.0, 98.0]]

L = CholeskyDecomposition.decompose(A)
x = CholeskyDecomposition.solve(L, [1.0, 2.0, 3.0])
det = CholeskyDecomposition.determinant(L)
```

## Структура

```
src/           - C++ код + pybind11 биндинги
Dockerfile     - сборка wheel в python:3.10-slim
test.py        - тесты (сравнение с numpy/scipy)
dist/          - собранный wheel
```
