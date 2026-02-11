import os
import torch

from typing import Callable, List, Optional
from datasets import Dataset

from aidp.ops.base_op import Evaluator
from aidp.utils.ppl import LocalPPL


class PPLEvaluator(Evaluator):
    def __init__(
        self,
        text_map: Callable[[dict], str],
        prefix_map: Optional[Callable[[dict], str]] = None,
        model_name: str = 'openai-community/gpt2',
        max_length: Optional[int] = 512,
        hf_cache_dir: str = '~/.cache/huggingface/hub',
        batch_size: int = 16,
        torch_num_threads: Optional[int] = None,
    ):
        super().__init__(text_map=text_map)
        self.prefix_map = prefix_map
        self.batch_size = batch_size
        self.ppl = LocalPPL(
            model_name=model_name,
            max_length=max_length,
            low_cpu_mem_usage=True,
            hf_cache_dir=hf_cache_dir,
        )
        
        if torch_num_threads is not None and torch_num_threads > 0:
            torch.set_num_threads(torch_num_threads)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

    def _get_texts(self, dataset: Dataset) -> List[str]:
        return [self.get_text(s) for s in dataset]
    
    def _get_prefixes(self, dataset: Dataset) -> Optional[List[str]]:
        if self.prefix_map is None:
            return None
        prefixes = []
        for s in dataset:
            p = self.prefix_map(s)
            prefixes.append("" if p is None else p)
        return prefixes
    
    def process(
        self,
        dataset: Dataset
    ) -> Dataset:
        
        # get texts and prefixes
        texts = self._get_texts(dataset)
        prefixes = self._get_prefixes(dataset)
        
        # calc ppl
        ppls = self.ppl.get_perplexity(
            texts, 
            batch_size=self.batch_size,
            prefix_texts=prefixes,
        )
        if isinstance(ppls, float):
            ppls = [ppls]
        
        new_list = []
        for s, ppl in zip(dataset, ppls):
            item = dict(s)
            item['ppl_score'] = float(ppl)
            new_list.append(item)
        evaluated = Dataset.from_list(new_list)
        return evaluated


def compute_perplexity(
    dataset: Dataset, 
    text_map: Callable[[dict], str],
    prefix_map: Optional[Callable[[dict], str]] = None,
    batch_size: int = 4,
) -> Dataset:
    """
    Calculate text perplexity for a given dataset.
    
    Note: Perplexity calculations are time-consuming, so please limit the size of the input dataset to no more than 10,000.
    You can use `select_by_random` to downsample the dataset first.
    
    Args:
        dataset (Dataset): The input dataset.
        text_map (Callable[[dict], str]): Function to extract text from each sample.
        prefix_map (Optional[Callable[[dict], str]]): Optional function to extract prefix or context text for each sample. Defaults to None.
        batch_size (int): Batch size for model inference. Defaults to 4.
    
    Returns: 
        Dataset: A new dataset with an additional column `'ppl_score'` containing the calculated perplexity values.
    
    Example:
    
    ```python
    from aidp import compute_perplexity
    
    # Example: calculate perplexity on a news dataset based on `content` field
    ppl_dataset = compute_perplexity(
        dataset,
        text_map=lambda x: x['content']
    )
    
    # Example with prefix conditioning
    ppl_dataset = compute_perplexity(
        dataset,
        text_map=lambda x: x['answer'],
        prefix_map=lambda x: f"Question: {x['question']}\nAnswer:"
    )
    ```
    """
    op = PPLEvaluator(
        text_map=text_map,
        prefix_map=prefix_map,
        batch_size=batch_size,
    )
    return op.process(dataset)
