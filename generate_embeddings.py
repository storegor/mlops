import os
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "300"

import torch
import numpy as np
import faiss
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm
import json

MODEL_NAME = "cointegrated/rubert-tiny2"
NUM_EMBEDDINGS = 100000
BATCH_SIZE = 64
MAX_LENGTH = 128
OUTPUT_DIR = "model_repository/faiss_search/faiss_data"


def generate_texts(n):
    templates = [
        "Текст номер {}",
        "Это предложение под номером {}",
        "Запись {} в базе данных",
        "Документ с идентификатором {}",
        "Элемент {} из коллекции",
        "Пример текста {}",
        "Строка данных {}",
        "Сообщение номер {}",
        "Запрос {} от пользователя",
        "Статья {} в каталоге",
    ]
    texts = []
    for i in range(n):
        template = templates[i % len(templates)]
        texts.append(template.format(i))
    return texts


def get_embeddings(model, tokenizer, texts, batch_size=64):
    model.eval()
    embeddings = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Эмбеддинги"):
            batch = texts[i:i + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt"
            )
            outputs = model(**encoded)
            cls_emb = outputs.last_hidden_state[:, 0, :].numpy()
            embeddings.append(cls_emb)
    
    return np.vstack(embeddings)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"Загрузка {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    
    print(f"Генерация {NUM_EMBEDDINGS} текстов")
    texts = generate_texts(NUM_EMBEDDINGS)
    
    print("Вычисление эмбеддингов")
    embeddings = get_embeddings(model, tokenizer, texts, BATCH_SIZE)
    print(f"Размер: {embeddings.shape}")
    
    embeddings = embeddings.astype(np.float32)
    faiss.normalize_L2(embeddings)
    
    print("Создание FAISS индекса")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"Векторов в индексе: {index.ntotal}")
    
    faiss.write_index(index, os.path.join(OUTPUT_DIR, "index.faiss"))
    
    with open(os.path.join(OUTPUT_DIR, "texts.json"), "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False)
    
    meta = {"model": MODEL_NAME, "count": NUM_EMBEDDINGS, "dim": dim}
    with open(os.path.join(OUTPUT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f)
    
    print("Проверка")
    query = embeddings[42:43]
    _, ids = index.search(query, 5)
    print(f"Запрос idx=42, результат: {ids[0].tolist()}")
    assert ids[0][0] == 42, "Первый результат должен совпадать"
    print("OK")


if __name__ == "__main__":
    main()

