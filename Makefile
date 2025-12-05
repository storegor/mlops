CXX = g++
CXXFLAGS = -std=c++11 -O3 -Wall -fPIC
PYBIND_INCLUDES = $(shell python3 -m pybind11 --includes)
PYTHON_LDFLAGS = $(shell python3-config --ldflags)
EXT_SUFFIX = $(shell python3-config --extension-suffix)

SRC_DIR = src
BUILD_DIR = build

SOURCES = $(SRC_DIR)/CholeskyDecomposition.cpp $(SRC_DIR)/bindings.cpp
OBJECTS = $(BUILD_DIR)/CholeskyDecomposition.o $(BUILD_DIR)/bindings.o
TARGET = _cholesky$(EXT_SUFFIX)

all: $(BUILD_DIR) $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/CholeskyDecomposition.o: $(SRC_DIR)/CholeskyDecomposition.cpp $(SRC_DIR)/CholeskyDecomposition.h
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) -c $< -o $@

$(BUILD_DIR)/bindings.o: $(SRC_DIR)/bindings.cpp $(SRC_DIR)/CholeskyDecomposition.h
	$(CXX) $(CXXFLAGS) $(PYBIND_INCLUDES) -I$(SRC_DIR) -c $< -o $@

$(TARGET): $(OBJECTS)
	$(CXX) -shared $(OBJECTS) -o $@ $(PYTHON_LDFLAGS)

build-wheel:
	python3 -m build

install: build-wheel
	pip install dist/cholesky_decomposition-*.whl --force-reinstall

test: install
	python3 test.py

clean:
	rm -rf $(BUILD_DIR) $(TARGET) dist/ *.egg-info build/

.PHONY: all clean build-wheel install test

