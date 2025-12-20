"""
Токенизатор для Triton (Python backend)
"""

import json
import numpy as np
import triton_python_backend_utils as pb_utils
from transformers import AutoTokenizer


class TritonPythonModel:
    
    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        
        output_config = pb_utils.get_output_config_by_name(
            self.model_config, "TOKEN_IDS"
        )
        self.output_dtype = pb_utils.triton_string_to_numpy(
            output_config["data_type"]
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            "cointegrated/rubert-tiny2"
        )
        
        self.max_length = 128
        
        print(f"RuBERT-tiny2 Tokenizer initialized with max_length={self.max_length}")
    
    def execute(self, requests):
        responses = []
        
        for request in requests:
            text_input = pb_utils.get_input_tensor_by_name(
                request, "TEXT_INPUT"
            )
            
            text_batch = [
                t.decode("utf-8") if isinstance(t, bytes) else str(t)
                for t in text_input.as_numpy().flatten()
            ]
            
            encoded = self.tokenizer(
                text_batch,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="np"
            )
            
            token_ids = encoded["input_ids"].astype(self.output_dtype)
            attention_mask = encoded["attention_mask"].astype(self.output_dtype)
            
            token_ids_tensor = pb_utils.Tensor(
                "TOKEN_IDS", token_ids
            )
            attention_mask_tensor = pb_utils.Tensor(
                "ATTENTION_MASK", attention_mask
            )
            
            response = pb_utils.InferenceResponse(
                output_tensors=[token_ids_tensor, attention_mask_tensor]
            )
            responses.append(response)
        
        return responses
    
    def finalize(self):
        print("Tokenizer finalized")
