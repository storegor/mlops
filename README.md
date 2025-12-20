# Домашнее задание: NVIDIA Triton и арифметическая интенсивность

## Описание

Конвертация модели в ONNX, анализ арифметической интенсивности, развёртывание в Triton и нагрузочное тестирование.

## Модель

Использована **RuBERT-tiny2** (`cointegrated/rubert-tiny2`):
- 3 transformer-слоя
- hidden_size = 312
- 12 attention heads
- ~29M параметров
- intermediate_size = 600

---

## Конвертация в ONNX

Скрипт `convert_to_onnx.py`:

1. Загружает RuBERT-tiny2 из HuggingFace
2. Оборачивает в класс с проекционным слоем (312 -> 32)
3. Экспортирует в ONNX с динамической осью батча
4. Сравнивает выходы PyTorch и ONNX

Класс-обёртка:

```python
class RuBertTinyWrapper(nn.Module):
    def __init__(self, model_name: str = "cointegrated/rubert-tiny2"):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        self.projection = nn.Linear(hidden_size, 32)
        
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        projected = self.projection(cls_output)
        return projected
```

Имена входов/выходов: `TOKEN_IDS`, `ATTENTION_MASK`, `PROJECTED_EMBEDDING`

### Результаты сравнения

| Batch Size | Max Abs Diff | Mean Abs Diff | Outputs Match |
|------------|--------------|---------------|---------------|
| 1          | 1.31e-06     | 5.40e-07      | +             |
| 4          | 2.71e-06     | 6.93e-07      | +             |
| 8          | 2.71e-06     | 6.66e-07      | +             |
| 16         | 3.46e-06     | 6.70e-07      | +             |
|------------|--------------|---------------|---------------|

---

## Анализ модели

### FLOPs (thop)

| Batch Size | Total FLOPs | FLOPs/sample | Parameters |
|------------|-------------|--------------|------------|
| 4          | ~1.4 GFLOPs | ~350 MFLOPs  | 29.4M      |
| 32         | ~11.2 GFLOPs| ~350 MFLOPs  | 29.4M      |
| 128        | ~44.8 GFLOPs| ~350 MFLOPs  | 29.4M      |
| 512        | ~179 GFLOPs | ~350 MFLOPs  | 29.4M      |

### Арифметическая интенсивность

AI = FLOPs / Bytes

#### Формулы

**1. Linear Layer (Fully Connected)**:
```
FLOPs = 2 × B × in_features × out_features
Memory = (B × in_features + in_features × out_features + out_features + B × out_features) × dtype_bytes
AI = FLOPs / Memory
```

**2. Multi-Head Self-Attention**:
```
QKV Projections: 3 × (2 × B × seq × hidden^2)
Attention Scores: 2 × B × heads × seq^2 × head_dim
Attention Output: 2 × B × heads × seq^2 × head_dim
Output Projection: 2 × B × seq × hidden^2

Total FLOPs = QKV + Scores + Output + Proj
Memory = inputs + weights + intermediates
```

**3. Feed-Forward Network**:
```
Linear1: 2 × B × seq × hidden × intermediate
GELU: ~10 × B × seq × intermediate
Linear2: 2 × B × seq × intermediate × hidden

Total FLOPs = Linear1 + GELU + Linear2
```

#### Результаты

Для FP32, seq_length=128:

| Batch Size |      Layer Type      |  FLOPs  | Memory (MB) | AI (FLOPS/byte) |
|------------|----------------------|---------|-------------|-----------------|
| **4**      | Multi-Head Attention | 7.82e8  |    5.22     |    **149.9**    |
|            | Feed-Forward Network | 3.88e8  |    3.07     |    **126.4**    |
|            | Transformer Block    | 1.19e9  |    8.39     |    **141.8**    |
|-----------------------------------------------------------------------------|
| **32**     | Multi-Head Attention | 6.26e9  |    41.8     |    **149.8**    |
|            | Feed-Forward Network | 3.10e9  |    24.6     |    **126.4**    |
|            | Transformer Block    | 9.50e9  |    67.2     |    **141.4**    |
|-----------------------------------------------------------------------------|
| **128**    | Multi-Head Attention | 2.50e10 |    167      |    **149.9**    |
|            | Feed-Forward Network | 1.24e10 |    98.3     |    **126.4**    |
|            | Transformer Block    | 3.80e10 |    269      |    **141.4**    |
|-----------------------------------------------------------------------------|
| **512**    | Multi-Head Attention | 1.00e11 |    669      |    **149.5**    |
|            | Feed-Forward Network | 4.96e10 |    393      |    **126.4**    |
|            | Transformer Block    | 1.52e11 |    1074     |    **141.5**    |
|-----------------------------------------------------------------------------|

### NVIDIA A10
|      Параметр    |  Значение   |
|------------------|-------------|
|    Архитектура   |    Ampere   |
| FP32 Performance | 31.2 TFLOPS |
| TF32 Performance | 62.5 TFLOPS |
| FP16 Performance | 125 TFLOPS  |
|       Память     | 24 GB GDDR6 |
| Memory Bandwidth |   600 GB/s  |
|        TDP       |    150W     |
|------------------|-------------|

Ridge Point = 31.2 TFLOPS / 600 GB/s = **52 FLOPS/byte**

- AI < 52 -> Memory-bound
- AI > 52 -> Compute-bound

### Выводы

|          Слой        |  AI  |     Статус    |
|----------------------|------|---------------|
| Multi-Head Attention | ~150 | Compute-bound |
| Feed-Forward Network | ~126 | Compute-bound |
| Projection (312->32) | ~15  | Memory-bound  |
|       LayerNorm      | ~5   | Memory-bound  |
|----------------------|------|---------------|

Основные слои (Attention, FFN) - compute-bound, GPU будет эффективно загружен.

---

## NVIDIA Triton

### Структура

```
model_repository/
├── tokenizer/                    # Python backend для токенизации
│   ├── config.pbtxt
│   └── 1/
│       └── model.py
├── rubert_onnx/                  # ONNX модель
│   ├── config.pbtxt
│   └── 1/
│       └── model.onnx
└── rubert_ensemble/              # Ensemble pipeline
    ├── 1/       
    └── config.pbtxt
```

### Конфигурации

**Tokenizer**:
```protobuf
name: "tokenizer"
backend: "python"
max_batch_size: 64

input [
  { name: "TEXT_INPUT", data_type: TYPE_STRING, dims: [ 1 ] }
]

output [
  { name: "TOKEN_IDS", data_type: TYPE_INT64, dims: [ 128 ] },
  { name: "ATTENTION_MASK", data_type: TYPE_INT64, dims: [ 128 ] }
]
```

**RuBERT ONNX**:
```protobuf
name: "rubert_onnx"
platform: "onnxruntime_onnx"
max_batch_size: 64

input [
  { name: "TOKEN_IDS", data_type: TYPE_INT64, dims: [ 128 ] },
  { name: "ATTENTION_MASK", data_type: TYPE_INT64, dims: [ 128 ] }
]

output [
  { name: "PROJECTED_EMBEDDING", data_type: TYPE_FP32, dims: [ 32 ] }
]

dynamic_batching {
  preferred_batch_size: [ 4, 8, 16, 32 ]
  max_queue_delay_microseconds: 100
}
```

**Ensemble**:
```protobuf
name: "rubert_ensemble"
platform: "ensemble"
max_batch_size: 64

input [
  { name: "TEXT_INPUT", data_type: TYPE_STRING, dims: [ 1 ] }
]

output [
  { name: "PROJECTED_EMBEDDING", data_type: TYPE_FP32, dims: [ 32 ] }
]

ensemble_scheduling {
  step [
    { model_name: "tokenizer", ... },
    { model_name: "rubert_onnx", ... }
  ]
}
```

### Запуск

```bash
python convert_to_onnx.py
docker-compose up -d triton
python sanity_check.py
```

---

## Нагрузочное тестирование

```bash
./run_perf_analyzer.sh
```

Concurrency: 1, 4, 8, 16, 32

**rubert_onnx**:

|   Concurrency |   Throughput (infer/sec) |   Avg Latency (ms) |   p95 Latency (ms) |
|             1 |                    57.29 |              16.15 |              19.71 |
|             4 |                    64.61 |              58.26 |             103.31 |
|             8 |                    62.37 |             114.18 |             189.96 |
|            16 |                    62.71 |             236.36 |             399.42 |
|            32 |                    62.8  |             454.73 |             749.32 |

**rubert_ensemble**:

|   Concurrency |   Throughput (infer/sec) |   Avg Latency (ms) |   p95 Latency (ms) |
|             1 |                    53.41 |              17.11 |              25.1  |
|             4 |                    59.95 |              63.4  |              86.16 |
|             8 |                    60.3  |             119.59 |             201.68 |
|            16 |                    61.28 |             256.15 |             322.72 |
|            32 |                    59.8  |             482.61 |             551.79 |

Throughput выходит на плато, начиная с concurrency ~4. Latency растёт вместе с concurrency.

Тестирование на Apple Silicon M1(CPU mode).

---

## Структура

```
.
├── convert_to_onnx.py      # Конвертация в ONNX
├── analyze_model.py        # Анализ FLOPs и AI
├── sanity_check.py         # Проверка Triton
├── run_perf_analyzer.sh    # Нагрузочное тестирование
├── model_repository/
│   ├── tokenizer/
│   ├── rubert_onnx/
│   └── rubert_ensemble/
└── perf_results/
```

## Запуск

```bash
pip install -r requirements.txt
python convert_to_onnx.py
python analyze_model.py
docker-compose up -d triton
python sanity_check.py
./run_perf_analyzer.sh
```
