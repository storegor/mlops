"""
Конвертация RuBERT-tiny2 в ONNX формат
"""

import os
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
import numpy as np
from pathlib import Path

os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "300"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"

from transformers import AutoModel, AutoTokenizer


class RuBertTinyWrapper(nn.Module):
    """Обёртка над RuBERT-tiny2 с проекционным слоем (hidden_size -> 32)"""
    
    def __init__(self, model_name: str = "cointegrated/rubert-tiny2", max_retries: int = 5):
        super().__init__()
        
        import time
        for attempt in range(max_retries):
            try:
                print(f"   Loading model (attempt {attempt + 1}/{max_retries})...")
                self.bert = AutoModel.from_pretrained(
                    model_name,
                    resume_download=True,
                    local_files_only=False
                )
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"   Download failed: {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise RuntimeError(f"Failed to download model after {max_retries} attempts: {e}")
        
        hidden_size = self.bert.config.hidden_size
        print(f"   Model hidden size: {hidden_size}")
        
        self.projection = nn.Linear(hidden_size, 32)
        
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        projected = self.projection(cls_output)
        
        return projected


def create_synthetic_inputs(
    batch_size: int = 4,
    seq_length: int = 128,
    vocab_size: int = 83828
) -> tuple[torch.Tensor, torch.Tensor]:
    """Создаёт синтетические входные данные для экспорта и тестирования"""
    input_ids = torch.randint(
        low=1,
        high=vocab_size - 1,
        size=(batch_size, seq_length),
        dtype=torch.long
    )
    
    attention_mask = torch.ones(
        batch_size, seq_length,
        dtype=torch.long
    )
    
    return input_ids, attention_mask


def export_to_onnx(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    output_path: str = "model_repository/rubert_onnx/1/model.onnx"
) -> None:
    """Экспортирует модель в ONNX формат"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    model.eval()
    
    print(f"Exporting model to ONNX: {output_path}")
    
    torch_version = tuple(map(int, torch.__version__.split('.')[:2]))
    use_dynamo = torch_version >= (2, 2)
    
    export_kwargs = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["TOKEN_IDS", "ATTENTION_MASK"],
        "output_names": ["PROJECTED_EMBEDDING"],
        "dynamic_axes": {
            "TOKEN_IDS": {0: "batch_size"},
            "ATTENTION_MASK": {0: "batch_size"},
            "PROJECTED_EMBEDDING": {0: "batch_size"}
        }
    }
    
    if use_dynamo:
        export_kwargs["dynamo"] = True
        print("   Using dynamo=True (PyTorch >= 2.2)")
    else:
        print(f"   Note: dynamo=True requires PyTorch >= 2.2 (current: {torch.__version__})")
    
    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        output_path,
        **export_kwargs
    )
    
    print(f"ONNX model saved to {output_path}")
    
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model validation passed!")


def compare_outputs(
    torch_model: nn.Module,
    onnx_path: str,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor
) -> dict:
    """Сравнивает выходы PyTorch и ONNX моделей"""
    torch_model.eval()
    with torch.no_grad():
        torch_output = torch_model(input_ids, attention_mask)
    torch_output_np = torch_output.numpy()
    
    ort_session = ort.InferenceSession(
        onnx_path,
        providers=["CPUExecutionProvider"]
    )
    
    ort_inputs = {
        "TOKEN_IDS": input_ids.numpy(),
        "ATTENTION_MASK": attention_mask.numpy()
    }
    
    ort_output = ort_session.run(None, ort_inputs)[0]
    
    abs_diff = np.abs(torch_output_np - ort_output)
    max_abs_diff = np.max(abs_diff)
    mean_abs_diff = np.mean(abs_diff)
    
    rel_diff = abs_diff / (np.abs(torch_output_np) + 1e-8)
    max_rel_diff = np.max(rel_diff)
    mean_rel_diff = np.mean(rel_diff)
    
    is_close = np.allclose(torch_output_np, ort_output, rtol=1e-3, atol=1e-5)
    
    results = {
        "max_absolute_difference": float(max_abs_diff),
        "mean_absolute_difference": float(mean_abs_diff),
        "max_relative_difference": float(max_rel_diff),
        "mean_relative_difference": float(mean_rel_diff),
        "outputs_match": is_close,
        "torch_output_shape": list(torch_output_np.shape),
        "onnx_output_shape": list(ort_output.shape)
    }
    
    return results


def main():
    print("ONNX Conversion for RuBERT-tiny2")
    
    model_name = "cointegrated/rubert-tiny2"
    print(f"\n1. Loading pretrained model: {model_name}")
    
    batch_size = 4
    seq_length = 128
    onnx_path = "model_repository/rubert_onnx/1/model.onnx"
    
    model = RuBertTinyWrapper(model_name)
    model.eval()
    
    print(f"\n2. Creating synthetic inputs (batch={batch_size}, seq_len={seq_length})")
    input_ids, attention_mask = create_synthetic_inputs(
        batch_size=batch_size,
        seq_length=seq_length
    )
    print(f"   input_ids shape: {input_ids.shape}")
    print(f"   attention_mask shape: {attention_mask.shape}")
    
    print("\n3. Exporting to ONNX format...")
    export_to_onnx(model, input_ids, attention_mask, onnx_path)
    
    print("\n4. Comparing PyTorch and ONNX outputs...")
    
    test_batch_sizes = [1, 4, 8, 16]
    
    for test_bs in test_batch_sizes:
        test_input_ids, test_attention_mask = create_synthetic_inputs(
            batch_size=test_bs,
            seq_length=seq_length
        )
        
        results = compare_outputs(
            model, onnx_path,
            test_input_ids, test_attention_mask
        )
        
        print(f"\n   Batch size: {test_bs}")
        print(f"   Output shapes - PyTorch: {results['torch_output_shape']}, ONNX: {results['onnx_output_shape']}")
        print(f"   Max absolute difference: {results['max_absolute_difference']:.2e}")
        print(f"   Mean absolute difference: {results['mean_absolute_difference']:.2e}")
        print(f"   Max relative difference: {results['max_relative_difference']:.2e}")
        print(f"   Mean relative difference: {results['mean_relative_difference']:.2e}")
        print(f"   Outputs match (rtol=1e-3, atol=1e-5): {results['outputs_match']}")
    
    print("ONNX conversion completed successfully!")
    
    return model, onnx_path


if __name__ == "__main__":
    main()

