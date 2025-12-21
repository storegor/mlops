import os
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "300"

import numpy as np
import tritonclient.http as httpclient
from transformers import AutoModel, AutoTokenizer
import torch
import json


MODEL_NAME = "cointegrated/rubert-tiny2"
TRITON_URL = "localhost:8000"


def get_embedding(model, tokenizer, text):
    model.eval()
    with torch.no_grad():
        encoded = tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        outputs = model(**encoded)
        emb = outputs.last_hidden_state[:, 0, :].numpy()
    return emb.astype(np.float32)


def query_triton(client, embedding):
    inputs = [httpclient.InferInput("EMBEDDING", embedding.shape, "FP32")]
    inputs[0].set_data_from_numpy(embedding)
    
    outputs = [httpclient.InferRequestedOutput("NEIGHBOR_IDS")]
    
    result = client.infer("faiss_search", inputs, outputs=outputs)
    return result.as_numpy("NEIGHBOR_IDS")


def main():
    print("Загрузка модели")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    
    with open("model_repository/faiss_search/faiss_data/texts.json", "r", encoding="utf-8") as f:
        texts = json.load(f)
    
    client = httpclient.InferenceServerClient(url=TRITON_URL)
    
    if not client.is_server_ready():
        print("Triton не готов")
        return
    
    test_indices = [0, 100, 1000, 50000, 99999]
    passed = 0
    
    for idx in test_indices:
        text = texts[idx]
        embedding = get_embedding(model, tokenizer, text)
        
        neighbors = query_triton(client, embedding)
        first_neighbor = neighbors[0][0]
        
        status = "OK" if first_neighbor == idx else "FAIL"
        print(f"idx={idx}: первый сосед={first_neighbor} [{status}]")
        
        if first_neighbor == idx:
            passed += 1
    
    print(f"\nРезультат: {passed}/{len(test_indices)}")
    
    if passed == len(test_indices):
        print("Все тесты пройдены")
    else:
        print("Есть ошибки")


if __name__ == "__main__":
    main()

