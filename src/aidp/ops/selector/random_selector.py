from pydantic import Field
from typing import Optional
from typing_extensions import Annotated
from datasets import Dataset

from aidp.ops.base_op import Selector
from aidp.utils.sample import random_sample


class RandomSelector(Selector):
    """
    Selector to random select samples.
    
    Example Code:
    ```python
    op = RandomSelector(select_num=4)
    res = op.process(ds)
    ```
    """
    
    def __init__(
        self,
        select_ratio: Optional[Annotated[float, Field(ge=0, le=1)]] = None,
        select_num: Optional[int] = None,
    ):
        super().__init__()
        self.select_ratio = select_ratio
        self.select_num = select_num

    def process(self, dataset: Dataset) -> Dataset:
        if len(dataset) <= 1:
            return dataset
        
        if self.select_ratio is None and self.select_num is None:
            return dataset
        
        if not self.select_ratio:
            select_num = self.select_num
        else:
            select_num = int(self.select_ratio * len(dataset))
            if self.select_num and self.select_num < select_num:
                select_num = self.select_num
        
        return random_sample(dataset, sample_number=select_num)


def select_by_random(
    dataset: Dataset,
    select_ratio: Optional[Annotated[float, Field(ge=0, le=1)]] = None,
    select_num: Optional[int] = None,
) -> Dataset:
    """
    Randomly select samples from the dataset.
    
    Args:
        dataset (Dataset): The input dataset.
        select_ratio (Optional[float]): The ratio of samples to select.
        select_num (Optional[int]): The number of samples to select.
    
    Returns:
        Dataset: The selected samples as a new dataset.
    """
    selector = RandomSelector(select_ratio=select_ratio, select_num=select_num)
    return selector.process(dataset)
