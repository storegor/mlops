"""
Анализ модели: FLOPs и арифметическая интенсивность
"""

import os
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "300"

import torch
import torch.nn as nn
from transformers import AutoModel
from thop import profile, clever_format
from typing import Dict, Tuple
import json


class RuBertTinyWrapper(nn.Module):
    
    def __init__(self, model_name: str = "cointegrated/rubert-tiny2"):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        self.projection = nn.Linear(hidden_size, 32)
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        projected = self.projection(cls_output)
        return projected


def calculate_flops(model: nn.Module, batch_size: int = 4, seq_length: int = 128) -> Tuple[float, float]:
    input_ids = torch.randint(1, 30000, (batch_size, seq_length), dtype=torch.long)
    attention_mask = torch.ones(batch_size, seq_length, dtype=torch.long)
    
    flops, params = profile(
        model, 
        inputs=(input_ids, attention_mask),
        verbose=False
    )
    
    return flops, params


def analyze_linear_layer_intensity(
    in_features: int,
    out_features: int,
    batch_size: int,
    seq_length: int = 1,
    dtype_bytes: int = 4
) -> Dict:
    total_elements = batch_size * seq_length
    
    flops = 2 * total_elements * in_features * out_features
    
    input_bytes = total_elements * in_features * dtype_bytes
    weight_bytes = in_features * out_features * dtype_bytes
    bias_bytes = out_features * dtype_bytes
    output_bytes = total_elements * out_features * dtype_bytes
    
    total_bytes = input_bytes + weight_bytes + bias_bytes + output_bytes
    arithmetic_intensity = flops / total_bytes
    
    return {
        "layer_type": "Linear",
        "dimensions": f"({in_features} -> {out_features})",
        "batch_size": batch_size,
        "seq_length": seq_length,
        "flops": flops,
        "memory_bytes": total_bytes,
        "arithmetic_intensity": arithmetic_intensity
    }


def analyze_attention_layer_intensity(
    hidden_size: int,
    num_heads: int,
    seq_length: int,
    batch_size: int,
    dtype_bytes: int = 4
) -> Dict:
    head_dim = hidden_size // num_heads
    
    qkv_flops = 3 * (2 * batch_size * seq_length * hidden_size * hidden_size)
    
    attn_scores_flops = 2 * batch_size * num_heads * seq_length * seq_length * head_dim
    
    attn_output_flops = 2 * batch_size * num_heads * seq_length * seq_length * head_dim
    
    output_proj_flops = 2 * batch_size * seq_length * hidden_size * hidden_size
    
    total_flops = qkv_flops + attn_scores_flops + attn_output_flops + output_proj_flops
    
    input_bytes = batch_size * seq_length * hidden_size * dtype_bytes
    qkv_weight_bytes = 3 * hidden_size * hidden_size * dtype_bytes
    attn_scores_bytes = batch_size * num_heads * seq_length * seq_length * dtype_bytes
    output_proj_bytes = hidden_size * hidden_size * dtype_bytes
    output_bytes = batch_size * seq_length * hidden_size * dtype_bytes
    qkv_intermediate_bytes = 3 * batch_size * seq_length * hidden_size * dtype_bytes
    
    total_bytes = (input_bytes + qkv_weight_bytes + qkv_intermediate_bytes + 
                   attn_scores_bytes + output_proj_bytes + output_bytes)
    
    arithmetic_intensity = total_flops / total_bytes
    
    return {
        "layer_type": "MultiHeadAttention",
        "hidden_size": hidden_size,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "batch_size": batch_size,
        "seq_length": seq_length,
        "flops": total_flops,
        "memory_bytes": total_bytes,
        "arithmetic_intensity": arithmetic_intensity
    }


def analyze_ffn_layer_intensity(
    hidden_size: int,
    intermediate_size: int,
    seq_length: int,
    batch_size: int,
    dtype_bytes: int = 4
) -> Dict:
    linear1_flops = 2 * batch_size * seq_length * hidden_size * intermediate_size
    gelu_flops = 10 * batch_size * seq_length * intermediate_size
    linear2_flops = 2 * batch_size * seq_length * intermediate_size * hidden_size
    
    total_flops = linear1_flops + gelu_flops + linear2_flops
    
    input_bytes = batch_size * seq_length * hidden_size * dtype_bytes
    w1_bytes = hidden_size * intermediate_size * dtype_bytes
    intermediate_bytes = batch_size * seq_length * intermediate_size * dtype_bytes
    w2_bytes = intermediate_size * hidden_size * dtype_bytes
    output_bytes = batch_size * seq_length * hidden_size * dtype_bytes
    
    total_bytes = input_bytes + w1_bytes + intermediate_bytes + w2_bytes + output_bytes
    arithmetic_intensity = total_flops / total_bytes
    
    return {
        "layer_type": "FeedForward",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "batch_size": batch_size,
        "seq_length": seq_length,
        "flops": total_flops,
        "memory_bytes": total_bytes,
        "arithmetic_intensity": arithmetic_intensity
    }


def analyze_transformer_block(
    hidden_size: int = 312,
    num_heads: int = 12,
    intermediate_size: int = 600,
    seq_length: int = 128,
    batch_size: int = 4,
    dtype_bytes: int = 4
) -> Dict:
    attention = analyze_attention_layer_intensity(
        hidden_size, num_heads, seq_length, batch_size, dtype_bytes
    )
    
    ffn = analyze_ffn_layer_intensity(
        hidden_size, intermediate_size, seq_length, batch_size, dtype_bytes
    )
    
    layernorm_flops = 2 * 5 * batch_size * seq_length * hidden_size
    layernorm_bytes = 2 * batch_size * seq_length * hidden_size * dtype_bytes * 2
    
    total_flops = attention["flops"] + ffn["flops"] + layernorm_flops
    total_bytes = attention["memory_bytes"] + ffn["memory_bytes"] + layernorm_bytes
    
    return {
        "layer_type": "TransformerBlock",
        "batch_size": batch_size,
        "seq_length": seq_length,
        "total_flops": total_flops,
        "total_memory_bytes": total_bytes,
        "arithmetic_intensity": total_flops / total_bytes,
        "attention": attention,
        "ffn": ffn,
        "layernorm_flops": layernorm_flops
    }


def nvidia_a10_analysis(arithmetic_intensity: float) -> Dict:
    A10_FP32_TFLOPS = 31.2
    A10_MEMORY_BW_GBS = 600
    
    ridge_point = (A10_FP32_TFLOPS * 1e12) / (A10_MEMORY_BW_GBS * 1e9)
    
    is_compute_bound = arithmetic_intensity > ridge_point
    
    if is_compute_bound:
        theoretical_tflops = A10_FP32_TFLOPS
        bottleneck = "Compute-bound"
    else:
        theoretical_tflops = arithmetic_intensity * A10_MEMORY_BW_GBS / 1000
        bottleneck = "Memory-bound"
    
    efficiency = min(arithmetic_intensity / ridge_point, 1.0) * 100
    
    return {
        "gpu": "NVIDIA A10",
        "fp32_tflops": A10_FP32_TFLOPS,
        "memory_bandwidth_gbs": A10_MEMORY_BW_GBS,
        "ridge_point_flops_per_byte": ridge_point,
        "layer_arithmetic_intensity": arithmetic_intensity,
        "is_compute_bound": is_compute_bound,
        "bottleneck": bottleneck,
        "theoretical_performance_tflops": theoretical_tflops,
        "compute_efficiency_percent": efficiency
    }


def main():
    print("Model Analysis - FLOPs and Arithmetic Intensity")

    
    hidden_size = 312
    num_heads = 12
    intermediate_size = 600
    num_layers = 3
    seq_length = 128
    
    print("\n   RuBERT-tiny2 Configuration:")
    print(f"   - Hidden size: {hidden_size}")
    print(f"   - Number of attention heads: {num_heads}")
    print(f"   - Intermediate size (FFN): {intermediate_size}")
    print(f"   - Number of layers: {num_layers}")
    print(f"   - Sequence length: {seq_length}")
    print(f"   - Data type: FP32 (4 bytes)")
    
    print("\n1. Loading model for FLOP analysis...")
    model = RuBertTinyWrapper()
    model.eval()
    
    print("\n2. Calculating FLOPs with thop library...")
    batch_sizes = [4, 32, 128, 512]
    
    results = {"flops_analysis": [], "transformer_block_analysis": [], "nvidia_a10_analysis": []}
    
    for bs in batch_sizes:
        flops, params = calculate_flops(model, batch_size=bs, seq_length=seq_length)
        flops_str, params_str = clever_format([flops, params], "%.3f")
        
        print(f"\n   Batch size: {bs}")
        print(f"   Total FLOPs: {flops_str}")
        print(f"   FLOPs per sample: {flops/bs:.2e}")
        print(f"   Parameters: {params_str}")
        
        results["flops_analysis"].append({
            "batch_size": bs,
            "total_flops": flops,
            "flops_per_sample": flops / bs,
            "parameters": params
        })
    

    print("3. Arithmetic Intensity Analysis for Transformer Block")
    
    for bs in batch_sizes:
        print(f"\n   {'='*60}")
        print(f"   Batch Size: {bs}")
        print(f"   {'='*60}")
        
        block = analyze_transformer_block(
            hidden_size=hidden_size,
            num_heads=num_heads,
            intermediate_size=intermediate_size,
            seq_length=seq_length,
            batch_size=bs
        )
        
        print(f"\n   [Transformer Block Summary]")
        print(f"   Total FLOPs: {block['total_flops']:.2e}")
        print(f"   Total Memory: {block['total_memory_bytes'] / 1e6:.2f} MB")
        print(f"   Arithmetic Intensity: {block['arithmetic_intensity']:.2f} FLOPS/byte")
        
        print(f"\n   [Multi-Head Attention]")
        attn = block['attention']
        print(f"   FLOPs: {attn['flops']:.2e}")
        print(f"   Memory: {attn['memory_bytes'] / 1e6:.2f} MB")
        print(f"   Arithmetic Intensity: {attn['arithmetic_intensity']:.2f} FLOPS/byte")
        
        print(f"\n   [Feed-Forward Network]")
        ffn = block['ffn']
        print(f"   FLOPs: {ffn['flops']:.2e}")
        print(f"   Memory: {ffn['memory_bytes'] / 1e6:.2f} MB")
        print(f"   Arithmetic Intensity: {ffn['arithmetic_intensity']:.2f} FLOPS/byte")
        
        a10 = nvidia_a10_analysis(block['arithmetic_intensity'])
        print(f"\n   [NVIDIA A10 Analysis]")
        print(f"   Ridge Point: {a10['ridge_point_flops_per_byte']:.2f} FLOPS/byte")
        print(f"   Layer Status: {a10['bottleneck']}")
        print(f"   Theoretical Performance: {a10['theoretical_performance_tflops']:.2f} TFLOPS")
        print(f"   Compute Efficiency: {a10['compute_efficiency_percent']:.1f}%")
        
        results["transformer_block_analysis"].append({
            "batch_size": bs,
            "block": block,
            "a10_analysis": a10
        })
    
    print("4. NVIDIA A10 Specifications and Analysis Summary")
    
    print("""
    NVIDIA A10 GPU Specifications:
    ├── Architecture: Ampere
    ├── FP32 Performance: 31.2 TFLOPS
    ├── TF32 Performance: 62.5 TFLOPS
    ├── FP16 Performance: 125 TFLOPS
    ├── Memory: 24 GB GDDR6
    ├── Memory Bandwidth: 600 GB/s
    └── TDP: 150W
    
    Ridge Point Calculation:
    Ridge Point = Peak Compute / Peak Memory Bandwidth
    Ridge Point = 31.2 TFLOPS / 600 GB/s = 52 FLOPS/byte
    
    Interpretation:
    - If Arithmetic Intensity < 52: Memory-bound (limited by memory bandwidth)
    - If Arithmetic Intensity > 52: Compute-bound (limited by compute units)
    """)
    
    print("\n   Layer-wise Analysis Summary:")
    print("   " + "-" * 60)
    print(f"   {'Layer':<25} {'AI (FLOPS/byte)':<18} {'Status':<15}")
    print("   " + "-" * 60)
    
    for bs in batch_sizes:
        print(f"\n   Batch Size: {bs}")
        
        attn = analyze_attention_layer_intensity(hidden_size, num_heads, seq_length, bs)
        attn_status = "Compute-bound" if attn['arithmetic_intensity'] > 52 else "Memory-bound"
        print(f"   {'Multi-Head Attention':<25} {attn['arithmetic_intensity']:<18.2f} {attn_status:<15}")
        
        ffn = analyze_ffn_layer_intensity(hidden_size, intermediate_size, seq_length, bs)
        ffn_status = "Compute-bound" if ffn['arithmetic_intensity'] > 52 else "Memory-bound"
        print(f"   {'Feed-Forward Network':<25} {ffn['arithmetic_intensity']:<18.2f} {ffn_status:<15}")
        
        proj = analyze_linear_layer_intensity(hidden_size, 32, bs, 1)
        proj_status = "Compute-bound" if proj['arithmetic_intensity'] > 52 else "Memory-bound"
        print(f"   {'Projection (312->32)':<25} {proj['arithmetic_intensity']:<18.2f} {proj_status:<15}")
    
    print("Analysis Complete!")
    
    with open("analysis_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\nResults saved to analysis_results.json")
    
    return results


if __name__ == "__main__":
    main()
