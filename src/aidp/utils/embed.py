import numpy as np

from loguru import logger
from typing import Optional, List, Callable
from rich.progress import track
from openai import OpenAI
from datasets import Dataset

from aidp.config import settings


class APIEmbeddingModel:
    
    def __init__(
        self, 
        model_name: Optional[str] = "qwen3-embedding-600m",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        text_map: Optional[Callable[[dict], str]] = None,
    ):
        self.model_name = model_name
        self.base_url = base_url or settings.openai_base_url
        self.api_key = api_key or settings.openai_api_key
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        self.text_map = text_map

    def __call__(
        self,
        input: List[str],
    ) -> List:
        response = self.client.embeddings.create(
            input=input,
            model=self.model_name,
        )
        return [item.embedding for item in response.data] if response.data else []
    
    def embed_dataset(self, dataset: Dataset, normalize: bool = True):
        embeddings = []
        keep_idx = []
        for i, sample in enumerate(track(dataset, total=len(dataset), description="Embedding dataset...")):
            try:
                text = self.text_map(sample)
                emb = self([text])
                embeddings.append(emb[0])
                keep_idx.append(i)
            except Exception as e:
                logger.warning(f"Embedding failed at {i}: {e}")
        
        if len(embeddings) == 0:
            return np.empty((0, 0), dtype=np.float32), np.asarray([], dtype=np.int64)
        
        X = np.asarray(embeddings, dtype=np.float32)
        if normalize:
            norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
            X = X / norms
        return X, np.asarray(keep_idx, dtype=np.int64)
    
