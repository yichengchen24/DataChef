from typing import Callable, Optional
from typing_extensions import Annotated
from pydantic import Field
from datasets import Dataset

from aidp.ops.base_op import Selector


class ScoreTopKSelector(Selector):
    """
    Select data using a score function.
    """
    
    def __init__(
        self,
        score_fn: Callable[[dict], float],
        top_ratio: Optional[Annotated[float, Field(ge=0, le=1)]] = None,
        top_k: Optional[int] = None,
        reverse: bool = True,
    ):
        """
        Initialization method.
        
        Args:
            score (Callable[[dict], float]): 打分函数，输入样本，输出分数
            top_ratio (Optional[float]): 范围 0 - 1，确定选择样本的比例
            top_k (Optional[int]): 确定选择样本的数量
            reverse (bool): 默认为 True，即选择分数更高的样本
        """
        super().__init__()
        assert top_ratio is not None or top_k is not None, "必须指定 top_ratio 或 top_k 之一"
        self.score_fn = score_fn
        self.top_ratio = top_ratio
        self.top_k = top_k
        self.reverse = reverse
    
    def _calc_k(self, total: int) -> int:
        by_ratio = int(total * self.top_ratio) if self.top_ratio is not None else total
        by_k = self.top_k if self.top_k is not None else total
        return max(0, min(by_k, by_ratio, total))
    
    def process(self, dataset: Dataset) -> Dataset:
        """
        Select.
        
        Args:
            dataset (Dataset): dataset to be selected.
            
        Returns:
            Dataset: selected dataset.
        """
        if len(dataset) <= 1:
            return dataset
        
        # calc score
        scored_ds = dataset.map(
            lambda s: {"_score": self.score_fn(s)},
            num_proc=1,
            keep_in_memory=True,
        )
        
        # sort and select top-k
        k = self._calc_k(len(scored_ds))
        if k >= len(scored_ds):
            return scored_ds.remove_columns("_score")
        
        top_ds = (
            scored_ds
            .sort("_score", reverse=self.reverse)
            .select(range(k))
            .remove_columns("_score")
        )
        return top_ds


def select_by_score(
    dataset: Dataset,
    score_fn: Callable[[dict], float],
    top_ratio: Optional[Annotated[float, Field(ge=0, le=1)]] = None,
    top_k: Optional[int] = None,
    reverse: bool = True,
) -> Dataset:
    """
    Select data using a score function.
    
    Args:
        dataset (Dataset): dataset to be selected.
        score_fn (Callable[[dict], float]): 任意指定的打分函数，输入样本，输出分数。例如可以基于文本长度、或者更加复杂的模型评分、困惑度等
        top_ratio (Optional[float]): 范围 0 - 1，确定选择样本的比例
        top_k (Optional[int]): 确定选择样本的数量
        reverse (bool): 默认为 True，即选择分数更高的样本
    
    Returns:
        Dataset: selected dataset.
    """
    selector = ScoreTopKSelector(
        score_fn=score_fn,
        top_ratio=top_ratio,
        top_k=top_k,
        reverse=reverse,
    )
    return selector.process(dataset)
