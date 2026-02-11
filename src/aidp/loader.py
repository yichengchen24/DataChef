from itertools import islice
from typing import Any, Dict, List, Union, cast, Optional

from datasets import (Dataset, DatasetDict, IterableDataset, IterableDatasetDict, get_dataset_config_names,
                      load_dataset, load_from_disk)
from datasets.config import HF_DATASETS_CACHE
from diskcache import Cache
from pathlib import Path

from aidp.utils.file_utils import find_files_with_suffix


class BaseLoader:
    """Base class to load dataset."""

    def load_dataset(self, *args) -> Dataset:
        raise NotImplementedError

    def preview(self,
                k: int = 3,
                stream_first: bool = True,
                **load_kwargs) -> Dict[str, List[dict]]:
        """
        Preview first *k* samples for every (config, split) pair.
        
        Returns:
        Dict[str, List[dict]]
            key: "config/split" 
            value: list of raws (dict)
        """
        results: Dict[str, List[dict]] = {}

        def _take(ds: Any, n: int) -> List[dict]:
            """Grab first *n* rows from iterable or Dataset"""
            if hasattr(ds, "take"):
                return list(ds.take(n))
            return [x for x in islice(iter(ds), n)]

        # get config
        cfgs: List[str] = []
        if isinstance(self, RemoteLoader):
            try:
                cfgs = get_dataset_config_names(self.path)
            except Exception as e:
                # logger.warning(f"get_dataset_config_names failed: {e}")
                pass

        cfgs = cfgs or [None]

        # iter cfg
        for cfg in cfgs:
            load_args = dict(load_kwargs)
            if cfg is not None:
                load_args["name"] = cfg

            # streaming first
            tried_stream = False
            if stream_first:
                try:
                    ds_iter = self.load_dataset(streaming=True, **load_args)
                    tried_stream = True
                    if isinstance(ds_iter, (DatasetDict, IterableDatasetDict)):
                        for split_name, split_ds in ds_iter.items():
                            samples = _take(split_ds, k)
                            results[f"{cfg or 'default'}/{split_name}"] = samples
                    else:
                        samples = _take(ds_iter, k)
                        results[f"{cfg or 'default'}/stream"] = samples
                except Exception as e:
                    # logger.info(f"Streaming failed for cfg={cfg}: {e}")
                    pass

            # load full dataset
            if (not tried_stream) or not results:
                ds_full = self.load_dataset(streaming=False, **load_args)
                if isinstance(ds_full, (DatasetDict, IterableDatasetDict)):
                    for split_name, split_ds in ds_full.items():
                        samples = _take(split_ds, k)
                        results[f"{cfg or 'default'}/{split_name}"] = samples
                else:
                    samples = _take(ds_full, k)
                    results[f"{cfg or 'default'}/train"] = samples

        return results


class LocalLoader(BaseLoader):
    """Load dataset from local files or local directory."""

    def __init__(
        self,
        dataset_path: str,
        type: str,
        suffixes: Union[str, List[str], None] = None,
        **kwargs,
    ):
        self.type = type,
        self.kwargs = kwargs
        self.data_files = find_files_with_suffix(dataset_path, suffixes)

    def load_dataset(self, **runtime_kwargs) -> Dataset:
        """Load dataset from local files or local directory."""
        # merge kwargs
        kwargs = {**self.kwargs, **runtime_kwargs}

        # load
        ds = load_dataset(
            self.type,
            data_files={key.strip("."): self.data_files[key]
                        for key in self.data_files},
            **kwargs,
        )
        return ds


class RemoteLoader(BaseLoader):
    """
    Load dataset from Hugging Face repo.
    
    Example Code:
    ```python
    loader = RemoteLoader("openlifescienceai/medmcqa", split="train")
    ds = loader.load_dataset()
    ```
    """

    def __init__(self, dataset_path: str, **kwargs):
        """
        Initialization method.
        
        Args:
            dataset_path: dataset_id of hugging face repo to be loaded.
            kwargs: extra args.
        """
        self.path = dataset_path
        self.kwargs = kwargs

    def preview(self,
                k: int = 3,
                stream_first: bool = True,
                **load_kwargs) -> Dict[str, List[dict]]:
        # Try to load from cache
        cache = Cache(HF_DATASETS_CACHE / '.aidp_cache')
        signature = str(sorted({'path': self.path, **self.kwargs, **load_kwargs}.items()))
        data = None

        if signature in cache:
            data = cast(Dict[str, List[dict]], cache[signature])
            for key, value in data.items():
                if len(value) >= k:
                    data[key] = value[:k]
                else:
                    data = None
                    break

        if data is None:
            data = super().preview(k, stream_first, **load_kwargs)
            cache[signature] = data
        return data

    def load_dataset(self, **runtime_kwargs) -> Dataset:
        """
        Load dataset from Hugging Face repo.
        
        Args:
            runtime_kwargs: Extra args to overwrite kwargs in init.
                name: config name for load_dataset
                split: split for load_dataset
        Returns:
            Dataset: loaded Hugging Face Dataset.
        """
        # merge kwargs
        kwargs = {**self.kwargs, **runtime_kwargs}

        # load
        ds = load_dataset(self.path, **kwargs)
        return ds


def load_local_dataset(
    path: str,
    name: str | None = None,
    split: str | None = None,
    num_samples: int | None = None,
    shuffle: bool = True,
) -> Dataset:
    """
    Load dataset from local disk.

    Args:
        path: 本地路径（可为文件、目录或通配符模式，如 "data/*.jsonl"）。
        name: 仅当 path 指向本地 dataset 脚本目录时可能需要（一般留空即可）。
        split: 指定 split；未指定时若只有一个 split 会自动取其唯一值。
        num_samples: 抽样条数；配合 streaming 优先迭代再实体化。
        shuffle: 是否打乱。

    Returns:
        Dataset
        
    Example:
    ```python
    from aidp import load_local_dataset

    ds = load_local_dataset("medmcqa", split="train")
    ```
    从本地 medmcqa 目录加载数据
    """

    def _infer_builder(p: str) -> Optional[str]:
        ext = Path(p).suffix.lower()
        if ext in (".jsonl", ".json"):
            return "json"
        if ext in (".csv", ".tsv"):
            return "csv"
        if ext in (".txt",):
            return "text"
        if ext in (".parquet", ".pq"):
            return "parquet"
        return None

    try:
        ds = load_from_disk(path)
    except Exception:
        builder = _infer_builder(path)
        try:
            if builder is None:
                ds = load_dataset(
                    path,
                    name=name,
                    split=split,
                    streaming=(num_samples is not None),
                )
            else:
                ds = load_dataset(
                    builder,
                    data_files=path,
                    split=split,
                    streaming=(num_samples is not None),
                )
        except Exception as e:
            if num_samples is None:
                raise e
            if builder is None:
                ds = load_dataset(path, name=name, split=split, streaming=False)
            else:
                ds = load_dataset(builder, data_files=path, split=split, streaming=False)

    if isinstance(ds, (DatasetDict, IterableDatasetDict)):
        if len(ds) == 1:
            ds = ds[list(ds.keys())[0]]
        else:
            raise ValueError(
                f'Please specify `split` of dataset `{path}`, choose from {list(ds.keys())}'
            )

    if shuffle:
        if isinstance(ds, IterableDataset):
            buffer_size = max(10000, (num_samples or 0) * 3)
            ds = ds.shuffle(buffer_size=buffer_size)
        else:
            ds = ds.shuffle()

    if num_samples is not None:
        ds = ds.take(num_samples)

    if isinstance(ds, IterableDataset):
        ds = Dataset.from_list(list(ds), features=ds.features)

    return ds


def load_remote_dataset(
    path: str,
    name: str | None = None,
    split: str | None = None,
    num_samples: int | None = None,
    shuffle: bool = True,
) -> Dataset:
    """
    Load dataset from Hugging Face repo.
    
    Args:
        path: dataset id of hugging face repo to be loaded.
        name: The config name to load.
        split: The split name to load.
        num_samples: The number of samples to take from the dataset.
        shuffle: Whether shuffle the dataset before take.
    Returns:
        Dataset: loaded Hugging Face Dataset.
        
    Example:
    ```python
    from aidp import load_remote_dataset

    ds = load_remote_dataset("openlifescienceai/medmcqa", split="train")
    ```
    """
    try:
        from aidp.utils.load import load_dataset as _load_dataset
        ds = _load_dataset(
            path,
            name=name,
            split=split,
            streaming=False,
            trust_remote_code=True,
            local_files_only=True,
        )
    except Exception:
        try:
            # Try to streaming load if need sample.
            ds = load_dataset(
                path,
                name=name,
                split=split,
                streaming=num_samples is not None,
                trust_remote_code=True)
        except Exception as e:
            if num_samples is None:
                raise e
            ds = load_dataset(
                path, name=name, split=split, streaming=False, trust_remote_code=True)

    if isinstance(ds, (DatasetDict, IterableDatasetDict)):
        if len(ds) == 1:
            ds = ds[list(ds.keys())[0]]
        else:
            raise ValueError(
                f'Please specify `split` of dataset `{path}`, choose from {list(ds.keys())}')

    if shuffle:
        if isinstance(ds, IterableDataset):
            buffer_size = max(10000, (num_samples or 0) * 3)
            ds = ds.shuffle(buffer_size=buffer_size)
        else:
            ds = ds.shuffle()

    if num_samples is not None:
        ds = ds.take(num_samples)

    if isinstance(ds, IterableDataset):
        ds = Dataset.from_list(list(ds), features=ds.features)

    return ds
