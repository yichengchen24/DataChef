from typing import List, Callable, Dict, Any
from datasets import Dataset

from aidp.ops.base_op import Generator
from aidp.utils.embed import APIEmbeddingModel


class EmbeddingGenerator(Generator):
    
    def __init__(
        self,
        text_map: Callable[[dict], str],
    ):
        self.emb_model = APIEmbeddingModel(text_map=text_map)
    
    def process(
        self,
        dataset: Dataset,
    ):
        X, keep_idx = self.emb_model.embed_dataset(dataset)
        
        embeddings_dict = {idx: emb for idx, emb in zip(keep_idx, X)}

        def add_emb(example, idx):
            if idx in embeddings_dict:
                example["emb"] = embeddings_dict[idx].tolist()
            else:
                example["emb"] = []
            return example

        dataset = dataset.map(add_emb, with_indices=True)
        
        return dataset


def generate_text_embeddings(text_map: Callable[[dict], str], dataset: Dataset) -> Dataset:
    """
    Generate embeddings for a given dataset.
    
    Args:
        text_map (Callable[[dict], str]): A function that extracts the text from each sample to calculate embedding.
        dataset: the input dataset.
    
    Returns:
        Dataset: A new dataset with an additional column `emb` containing the embedding for each sample.
    
    Examples:
    
    # We calculate the embedding according to the `question` field of each sample.
    ```python
    from aidp import generate_text_embeddings
    
    emb_dataset = generate_text_embeddings(text_map=lambda x: x['question'], dataset=dataset)
    ```
    """
    op = EmbeddingGenerator(text_map=text_map)
    return op.process(dataset)
