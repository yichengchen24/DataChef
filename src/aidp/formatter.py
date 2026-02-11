from typing import Dict, List, Optional, Callable
from datasets import Dataset

from aidp.data import FieldSpec, ShareGPTFieldMap, ShareGPTSample


class BaseFormatter:
    """Base class to format dataset."""
    
    def format_dataset(self, *args):
        raise NotImplementedError


class ShareGPTFormatter(BaseFormatter):
    """
    Convert Hugging Face Dataset to ShareGPT Format.
    注意，aidp 其它操作是针对 Hugging Face Dataset 进行的，ShareGPTSample 格式是用于 LLama Factory 训练的格式，请在其它操作完成后再进行格式转化。
    
    Attributes of ShareGPTSample:
    - dialogs (list[dict]): 对话数据列表，每个元素是一个 dict，包括 role 和 content，role 为 system，user 或 assistant。
    
    例如:
    ```python
    sample = ShareGPTSample(
        dialogs=[
            {"role": "system", "content": "xxx"},
            {"role": "user", "content": "xxx"},
            {"role": "assistant", "content": "xxx"},
        ]
    )
    ```
    
    Example Code:
    ```python
    field_map = ShareGPTFieldMap(
        user=lambda x: (
            f"Question: {x['question']}\n\nChoices:\n"
            f"A: {x['choices'][0]}\n"
            f"B: {x['choices'][1]}\n"
            f"C: {x['choices'][2]}\n"
            f"D: {x['choices'][3]}\n"
        ),
        assistant="answer",
    )
    formatter = ShareGPTFormatter(field_map=field_map)
    training_ds = formatter.format_dataset(ds)
    ```
    """
    
    def __init__(self, field_map: Optional[ShareGPTFieldMap] = None) -> None:
        """初始化 ShareGPTFormatter 实例，并指定 ShareGPTFieldMap 对象以完成数据字段映射。

        Args:
            field_map (Optional[ShareGPTFieldMap]): 用于描述字段映射关系的对象。

            Attributes:
            - system: 数据源中对应系统提示的字段名或字段元组
            - user: 数据源中对应用户输入的字段名或字段元组
            - assistant: 数据源中对应模型输出的字段名或字段元组

            例如:
            ```python
            field_map = ShareGPTFieldMap(
                user=lambda x: f"{x['instruction']\nx['input']}",
                assistant=lambda x: f"{x['output']}"
            )
            ```
            上述映射会把数据源里的 `"instruction"` 与 `"input"` 合并后作为 `ShareGPTSample` 中 user 角色内容，
            而 `"output"` 则映射为 assistant 角色内容。

        Returns:
            None
        """
        self.field_map = field_map or ShareGPTFieldMap()
    
    def resolve_field(self, spec: FieldSpec, data: Dict) -> Optional[str]:
        if spec is None:
            return None
        
        if callable(spec):
            try:
                v = spec(data)
                return str(v) if v is not None else None
            except:
                raise ValueError(f"FieldMap {spec} can not process data with {data.keys()}.")
    
    def extract_dialogs(self, data: Dict) -> List[Dict[str, str]]:
        # direct extraction
        if "dialogs" in data and isinstance(data["dialogs"], list):
            return [
                {"role": d["role"], "content": d["content"]}
                for d in data["dialogs"]
                if isinstance(d, dict) and "role" in d and "content" in d
            ]
        
        # use field_map to extract dialogs
        dialogs = []
        for role, spec in [
            ("system", self.field_map.system),
            ("user", self.field_map.user),
            ("assistant", self.field_map.assistant),
        ]:
            content = self.resolve_field(spec, data)
            if content:
                dialogs.append({"role": role, "content": content})
                
        return dialogs
        
    def format(self, data: Dict) -> Optional[ShareGPTSample]:
        """Convert data to ShareGPT format."""
        dialogs = self.extract_dialogs(data)
        return ShareGPTSample(dialogs=dialogs) if len(dialogs) else None
    
    def format_dataset(self, dataset: Dataset) -> Dataset:
        """
        Convert dataset to ShareGPT format.
        
        Args:
            dataset (Dataset): Hugging Face 格式 dataset
        
        Return:
            List[ShareGPTSample]: ShareGPT 格式数据列表 (非 Dataset 格式)
        """
        return Dataset.from_list([f.model_dump() for ex in dataset if (f := self.format(ex)) is not None])
    
    
def format_to_sharegpt(
    dataset: Dataset, 
    system_map: Optional[Callable[[dict], str]] = None,
    user_map: Optional[Callable[[dict], str]] = None,
    assistant_map: Optional[Callable[[dict], str]] = None,
) -> Dataset:
    """
    Convert Dataset to ShareGPT format Dataset.
    
    Args:
        dataset (Dataset): Hugging Face 格式 dataset
        system_map (Optional[Callable[[dict], str]]): callable function，从数据源中得到对话的 system prompt
        user_map: callable function，从数据源中得到对话的 user prompt
        assistant_map: callable function，从数据源中得到对话的 assistant response
    
    Returns:
        Dataset: ShareGPT 格式数据集
            - dialogs (list[dict]): 对话数据列表，每个元素是一个 dict，包括 role 和 content，role 为 system，user 或 assistant。
            
            例如:
            {'dialogs': [
                {"role": "system", "content": "xxx"},
                {"role": "user", "content": "xxx"},
                {"role": "assistant", "content": "xxx"},
            ]}
            要访问全部 user 角色内容，可以使用 '\\n'.join([d['content'] for d in sample['dialogs'] if d['role'] == 'user'])
            
    Example Code:
        ```python
        formatted_ds = format_to_sharegpt(
            ds, 
            user_map=lambda x: f"{x['instruction']\\nx['input']}",
            assistant_map=lambda x: f"{x['output']}"
        )
        ```
        上述代码会把原 HuggingFace Dataset ds 转化为 ShareGPT 格式，其包含一个 feature `dialogs`，其中 dialogs 的每个元素是一个字典列表。
        数据源里的 `"instruction"` 与 `"input"` 合并后作为 dialogs 中 user 角色内容，而 `"output"` 则映射为 assistant 角色内容。
    """
    field_map = ShareGPTFieldMap(
        system=system_map,
        user=user_map,
        assistant=assistant_map,
    )
    formatter = ShareGPTFormatter(field_map)
    return formatter.format_dataset(dataset)
