# FAISS + Triton

Поиск ближайших соседей через Triton Inference Server.

## Что делает

1. Генерирует 100к эмбеддингов текстов (RuBERT-tiny2)
2. Строит FAISS индекс
3. Triton модель принимает вектор, возвращает ID ближайших соседей
4. Тест проверяет что для каждого текста первый сосед = он сам

## Структура

```
.
├── generate_embeddings.py
├── test_faiss.py
├── model_repository/
│   └── faiss_search/
│       ├── config.pbtxt
│       ├── 1/
│       │   └── model.py
│       └── faiss_data/          # создается после generate_embeddings.py
│           ├── index.faiss
│           ├── texts.json
│           └── meta.json
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .gitignore
```

## Запуск

```bash
pip install -r requirements.txt

python generate_embeddings.py

docker-compose up -d

python test_faiss.py
```

## Модель

RuBERT-tiny2: 312-мерные эмбеддинги, ~29M параметров.

## FAISS

IndexFlatIP с L2-нормализацией (косинусное сходство).

## Triton

Вход: `EMBEDDING` [312] FP32
Выход: `NEIGHBOR_IDS` [10] INT64
