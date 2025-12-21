import json
import numpy as np
import faiss
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    
    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        
        index_path = "/models/faiss_search/faiss_data/index.faiss"
        self.index = faiss.read_index(index_path)
        self.k = 10
        
        print(f"FAISS индекс загружен, векторов: {self.index.ntotal}")
    
    def execute(self, requests):
        responses = []
        
        for request in requests:
            embedding = pb_utils.get_input_tensor_by_name(request, "EMBEDDING")
            query = embedding.as_numpy().astype(np.float32)
            
            faiss.normalize_L2(query)
            
            _, indices = self.index.search(query, self.k)
            
            out_tensor = pb_utils.Tensor("NEIGHBOR_IDS", indices.astype(np.int64))
            response = pb_utils.InferenceResponse(output_tensors=[out_tensor])
            responses.append(response)
        
        return responses
    
    def finalize(self):
        pass

