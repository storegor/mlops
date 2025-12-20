"""
Проверка работоспособности Triton сервера
"""

import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import np_to_triton_dtype
import argparse
import sys


def create_http_client(url: str = "localhost:8000") -> httpclient.InferenceServerClient:
    try:
        client = httpclient.InferenceServerClient(url=url)
        if not client.is_server_live():
            raise ConnectionError("Triton server is not live")
        if not client.is_server_ready():
            raise ConnectionError("Triton server is not ready")
        return client
    except Exception as e:
        print(f"Failed to connect to Triton server at {url}: {e}")
        sys.exit(1)


def test_tokenizer(client: httpclient.InferenceServerClient) -> dict:
    print("Testing: tokenizer")
    
    if not client.is_model_ready("tokenizer"):
        raise RuntimeError("Model 'tokenizer' is not ready")
    
    metadata = client.get_model_metadata("tokenizer")
    print(f"Model: {metadata['name']}")
    print(f"Inputs: {[inp['name'] for inp in metadata['inputs']]}")
    print(f"Outputs: {[out['name'] for out in metadata['outputs']]}")
    
    test_texts = [
        "Привет, это тестовое предложение для токенизатора.",
        "Машинное обучение — это увлекательно!",
        "NVIDIA Triton Inference Server очень мощный.",
        "Глубокое обучение помогает понимать естественный язык."
    ]
    
    text_array = np.array([[text] for text in test_texts], dtype=object)
    
    inputs = [
        httpclient.InferInput("TEXT_INPUT", text_array.shape, "BYTES")
    ]
    inputs[0].set_data_from_numpy(text_array)
    
    outputs = [
        httpclient.InferRequestedOutput("TOKEN_IDS"),
        httpclient.InferRequestedOutput("ATTENTION_MASK")
    ]
    
    print(f"\nSending {len(test_texts)} texts for tokenization...")
    result = client.infer("tokenizer", inputs, outputs=outputs)
    
    token_ids = result.as_numpy("TOKEN_IDS")
    attention_mask = result.as_numpy("ATTENTION_MASK")
    
    print(f"\nResults:")
    print(f"  Token IDs shape: {token_ids.shape}")
    print(f"  Attention Mask shape: {attention_mask.shape}")
    print(f"  First sequence tokens (first 20): {token_ids[0][:20]}")
    print(f"  First sequence mask (first 20): {attention_mask[0][:20]}")
    
    assert token_ids.shape == (len(test_texts), 128), f"Unexpected token_ids shape: {token_ids.shape}"
    assert attention_mask.shape == (len(test_texts), 128), f"Unexpected attention_mask shape: {attention_mask.shape}"
    
    print("\nTokenizer test PASSED")
    
    return {
        "token_ids": token_ids,
        "attention_mask": attention_mask
    }


def test_rubert_onnx(
    client: httpclient.InferenceServerClient,
    token_ids: np.ndarray = None,
    attention_mask: np.ndarray = None
) -> np.ndarray:
    print("Testing: rubert_onnx")
    
    if not client.is_model_ready("rubert_onnx"):
        raise RuntimeError("Model 'rubert_onnx' is not ready")
    
    metadata = client.get_model_metadata("rubert_onnx")
    print(f"Model: {metadata['name']}")
    print(f"Inputs: {[inp['name'] for inp in metadata['inputs']]}")
    print(f"Outputs: {[out['name'] for out in metadata['outputs']]}")
    
    batch_size = 4
    seq_length = 128
    
    if token_ids is None:
        token_ids = np.random.randint(1, 30000, size=(batch_size, seq_length), dtype=np.int64)
    if attention_mask is None:
        attention_mask = np.ones((batch_size, seq_length), dtype=np.int64)
    
    inputs = [
        httpclient.InferInput("TOKEN_IDS", token_ids.shape, "INT64"),
        httpclient.InferInput("ATTENTION_MASK", attention_mask.shape, "INT64")
    ]
    inputs[0].set_data_from_numpy(token_ids)
    inputs[1].set_data_from_numpy(attention_mask)
    
    outputs = [
        httpclient.InferRequestedOutput("PROJECTED_EMBEDDING")
    ]
    
    print(f"\nSending batch of {token_ids.shape[0]} sequences...")
    result = client.infer("rubert_onnx", inputs, outputs=outputs)
    
    embeddings = result.as_numpy("PROJECTED_EMBEDDING")
    
    print(f"\nResults:")
    print(f"  Output shape: {embeddings.shape}")
    print(f"  First embedding (first 10 values): {embeddings[0][:10]}")
    print(f"  Embedding stats - min: {embeddings.min():.4f}, max: {embeddings.max():.4f}, mean: {embeddings.mean():.4f}")
    
    assert embeddings.shape == (token_ids.shape[0], 32), f"Unexpected output shape: {embeddings.shape}"
    
    print("\nRuBERT ONNX test PASSED")
    
    return embeddings


def test_ensemble(client: httpclient.InferenceServerClient) -> np.ndarray:
    print("Testing: rubert_ensemble (end-to-end)")
    
    if not client.is_model_ready("rubert_ensemble"):
        raise RuntimeError("Model 'rubert_ensemble' is not ready")
    
    metadata = client.get_model_metadata("rubert_ensemble")
    print(f"Model: {metadata['name']}")
    print(f"Platform: ensemble")
    print(f"Inputs: {[inp['name'] for inp in metadata['inputs']]}")
    print(f"Outputs: {[out['name'] for out in metadata['outputs']]}")
    
    test_texts = [
        "Быстрая коричневая лиса прыгает через ленивую собаку.",
        "Искусственный интеллект трансформирует индустрии.",
        "Обработка естественного языка позволяет машинам понимать текст.",
        "Triton сервер обеспечивает высокопроизводительный инференс."
    ]
    
    text_array = np.array([[text] for text in test_texts], dtype=object)
    
    inputs = [
        httpclient.InferInput("TEXT_INPUT", text_array.shape, "BYTES")
    ]
    inputs[0].set_data_from_numpy(text_array)
    
    outputs = [
        httpclient.InferRequestedOutput("PROJECTED_EMBEDDING")
    ]
    
    print(f"\nSending {len(test_texts)} texts through ensemble pipeline...")
    result = client.infer("rubert_ensemble", inputs, outputs=outputs)
    
    embeddings = result.as_numpy("PROJECTED_EMBEDDING")
    
    print(f"\nResults:")
    print(f"  Output shape: {embeddings.shape}")
    print(f"  First embedding (first 10 values): {embeddings[0][:10]}")
    print(f"  Embedding stats - min: {embeddings.min():.4f}, max: {embeddings.max():.4f}, mean: {embeddings.mean():.4f}")
    
    assert embeddings.shape == (len(test_texts), 32), f"Unexpected output shape: {embeddings.shape}"
    
    embedding_diffs = []
    for i in range(len(test_texts)):
        for j in range(i + 1, len(test_texts)):
            diff = np.linalg.norm(embeddings[i] - embeddings[j])
            embedding_diffs.append(diff)
    
    avg_diff = np.mean(embedding_diffs)
    print(f"  Average L2 distance between embeddings: {avg_diff:.4f}")
    
    if avg_diff > 0.01:
        print("  Embeddings are distinct for different inputs")
    else:
        print("  Warning: Embeddings are suspiciously similar")
    
    print("\nEnsemble test PASSED")
    
    return embeddings


def test_batch_sizes(client: httpclient.InferenceServerClient):
    print("Testing: Dynamic Batch Sizes")
    
    test_sizes = [1, 4, 8, 16, 32]
    
    for batch_size in test_sizes:
        token_ids = np.random.randint(1, 30000, size=(batch_size, 128), dtype=np.int64)
        attention_mask = np.ones((batch_size, 128), dtype=np.int64)
        
        inputs = [
            httpclient.InferInput("TOKEN_IDS", token_ids.shape, "INT64"),
            httpclient.InferInput("ATTENTION_MASK", attention_mask.shape, "INT64")
        ]
        inputs[0].set_data_from_numpy(token_ids)
        inputs[1].set_data_from_numpy(attention_mask)
        
        outputs = [httpclient.InferRequestedOutput("PROJECTED_EMBEDDING")]
        
        result = client.infer("rubert_onnx", inputs, outputs=outputs)
        embeddings = result.as_numpy("PROJECTED_EMBEDDING")
        
        assert embeddings.shape == (batch_size, 32), f"Batch size {batch_size}: unexpected shape {embeddings.shape}"
        print(f"  Batch size {batch_size}: output shape {embeddings.shape}")
    
    print("\nDynamic batching test PASSED")


def get_server_statistics(client: httpclient.InferenceServerClient):
    print("Server Statistics")
    
    try:
        for model_name in ["tokenizer", "rubert_onnx", "rubert_ensemble"]:
            if client.is_model_ready(model_name):
                stats = client.get_inference_statistics(model_name)
                if stats.get("model_stats"):
                    model_stats = stats["model_stats"][0]
                    print(f"\n{model_name}:")
                    if "inference_stats" in model_stats:
                        inf_stats = model_stats["inference_stats"]
                        if "success" in inf_stats:
                            success = inf_stats["success"]
                            print(f"  Successful inferences: {success.get('count', 0)}")
                            print(f"  Total time (ns): {success.get('ns', 0)}")
    except Exception as e:
        print(f"Could not get statistics: {e}")


def main():
    parser = argparse.ArgumentParser(description="Triton Sanity Check Script")
    parser.add_argument(
        "--url", 
        type=str, 
        default="localhost:8000",
        help="Triton server HTTP URL (default: localhost:8000)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    args = parser.parse_args()
    
    print("TRITON INFERENCE SERVER - SANITY CHECK")
    print(f"Server URL: {args.url}")
    
    client = create_http_client(args.url)
    
    print("\nConnected to Triton server")
    
    print("\nAvailable models:")
    for model in ["tokenizer", "rubert_onnx", "rubert_ensemble"]:
        try:
            if client.is_model_ready(model):
                print(f"  {model} - READY")
            else:
                print(f"  {model} - NOT READY")
        except Exception as e:
            print(f"  {model} - ERROR: {e}")
    
    all_passed = True
    
    try:
        tokenizer_result = test_tokenizer(client)
        
        test_rubert_onnx(
            client,
            tokenizer_result["token_ids"],
            tokenizer_result["attention_mask"]
        )
        
        test_ensemble(client)
        test_batch_sizes(client)
        get_server_statistics(client)
        
    except Exception as e:
        print(f"\nTest FAILED: {e}")
        all_passed = False
        import traceback
        traceback.print_exc()
    
    print("SANITY CHECK SUMMARY")
    
    if all_passed:
        print("\nALL TESTS PASSED")
        print("\nThe Triton Inference Server is correctly configured and")
        print("all models are functioning as expected.")
        return 0
    else:
        print("\nSOME TESTS FAILED")
        print("\nPlease check the error messages above and verify your")
        print("model configurations.")
        return 1


if __name__ == "__main__":
    exit(main())
