#!/bin/bash
# Нагрузочное тестирование через perf_analyzer

set -e

TRITON_URL="${TRITON_URL:-localhost:8000}"
TRITON_GRPC_URL="${TRITON_GRPC_URL:-localhost:8001}"
OUTPUT_DIR="perf_results"
CONCURRENCY_LEVELS="1 4 8 16 32"
MEASUREMENT_INTERVAL=5000  # 5 seconds

mkdir -p $OUTPUT_DIR

echo "NVIDIA Triton Performance Analysis"
echo "Server URL: $TRITON_URL"
echo "Output directory: $OUTPUT_DIR"
echo ""

PERF_ANALYZER_IMAGE="nvcr.io/nvidia/tritonserver:25.08-py3-sdk"

run_perf_test() {
    local model_name=$1
    local input_file=$2
    local protocol=${3:-http}
    
    echo ""
    echo "Testing model: $model_name"
    
    for concurrency in $CONCURRENCY_LEVELS; do
        echo ""
        echo "--- Concurrency: $concurrency ---"
        
        output_file="$OUTPUT_DIR/${model_name}_concurrency_${concurrency}.csv"
        log_file="$OUTPUT_DIR/${model_name}_log.txt"
        
        input_filename=$(basename "$input_file")
        
        if [ "$protocol" == "grpc" ]; then
            docker run --rm --network host \
                -v "$(pwd)/$OUTPUT_DIR:/workspace/perf_results" \
                $PERF_ANALYZER_IMAGE \
                perf_analyzer \
                -m $model_name \
                -u $TRITON_GRPC_URL \
                -i grpc \
                --concurrency-range $concurrency \
                --measurement-mode count_windows \
                --measurement-request-count 50 \
                --stability-percentage 999 \
                --percentile 95 \
                -f /workspace/perf_results/${model_name}_concurrency_${concurrency}.csv \
                --input-data /workspace/perf_results/$input_filename 2>&1 | tee -a "$log_file"
        else
            docker run --rm --network host \
                -v "$(pwd)/$OUTPUT_DIR:/workspace/perf_results" \
                $PERF_ANALYZER_IMAGE \
                perf_analyzer \
                -m $model_name \
                -u $TRITON_URL \
                -i http \
                --concurrency-range $concurrency \
                --measurement-mode count_windows \
                --measurement-request-count 50 \
                --stability-percentage 999 \
                --percentile 95 \
                -f /workspace/perf_results/${model_name}_concurrency_${concurrency}.csv \
                --input-data /workspace/perf_results/$input_filename 2>&1 | tee -a "$log_file"
        fi
    done
}

echo "Creating synthetic input data..."

cat > $OUTPUT_DIR/rubert_onnx_input.json << 'EOF'
{
    "data": [
        {
            "TOKEN_IDS": {
                "content": [101, 7592, 1010, 2023, 2003, 1037, 3231, 6251, 1012, 102, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                "shape": [128]
            },
            "ATTENTION_MASK": {
                "content": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                "shape": [128]
            }
        }
    ]
}
EOF

cat > $OUTPUT_DIR/ensemble_input.json << 'EOF'
{
    "data": [
        {
            "TEXT_INPUT": {
                "content": ["Привет, это тестовое предложение для анализа производительности."],
                "shape": [1]
            }
        }
    ]
}
EOF

echo ""
echo "Running Performance Tests"

echo ""
echo "1. Testing rubert_onnx model..."
run_perf_test "rubert_onnx" "$OUTPUT_DIR/rubert_onnx_input.json" "http"

echo ""
echo "2. Testing rubert_ensemble model..."
run_perf_test "rubert_ensemble" "$OUTPUT_DIR/ensemble_input.json" "http"

echo ""
echo "Готово! Результаты в: $OUTPUT_DIR/"
ls -la $OUTPUT_DIR/
