from typing import Callable
from datasets import Dataset

from aidp.ops.base_op import Selector


class BooleanFilterSelector(Selector):
    """
    Select data using a boolean function.
    """
    
    def __init__(
        self,
        filter_fn: Callable[[dict], bool],
    ):
        """
        Initialization method.
        
        Args:
            filter_fn (Callable[[dict], bool]): 输入单条样本，返回 True/False
        """
        super().__init__()
        self.filter_fn = filter_fn
    
    def process(self, dataset: Dataset) -> Dataset:
        """
        Select.
        
        Args:
            dataset (Dataset): dataset to be selected.
            
        Returns:
            Dataset: selected dataset.
        """
        # boolean filter
        filtered = dataset.filter(
            self.filter_fn,
            num_proc=1,
            keep_in_memory=True,
        )
        
        return filtered


def select_by_filter(
    dataset: Dataset,
    filter_fn: Callable[[dict], bool],
) -> Dataset:
    """
    Select data using a boolean function.
    
    Args:
        dataset (Dataset): dataset to be selected.
        filter_fn (Callable[[dict], bool]): 输入单条样本，返回 True/False
        
    Returns:
        Dataset: selected dataset.
    """
    selector = BooleanFilterSelector(filter_fn=filter_fn)
    return selector.process(dataset)
