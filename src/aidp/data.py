import jsonlines as jsonl

from datasets import Dataset
from rich.progress import track
from pathlib import Path
from pydantic import BaseModel, Field
from typing import Optional, Callable, Dict
from typing_extensions import TypedDict


FieldSpec = Optional[Callable[[Dict], str]]

class DialogType(TypedDict):
    """Schema for a dialog type."""
    role: str
    content: str


class ShareGPTFieldMap(BaseModel):
    """Schema for a ShareGPT field map."""
    system: FieldSpec = Field(None, description="columns for system role")
    user: FieldSpec = Field(None, description="columns for user role")
    assistant: FieldSpec = Field(None, description="columns for assistant role")
    
    
class ShareGPTSample(BaseModel):
    """Schema for a ShareGPT sample."""
    dialogs: list[DialogType] = Field(None)
    
    
def dump_dataset(dataset: Dataset, filename: str | Path):
    """Dump a dataset to a JSON Lines file.
    
    Args: 
        dataset (Dataset): 要保存的数据集。 
        filename (str | Path): 要保存的路径。 
    
    Returns: 
        None
    """
    with jsonl.open(filename, "w") as writer:
        for dp in track(dataset):
            writer.write(dp)
            