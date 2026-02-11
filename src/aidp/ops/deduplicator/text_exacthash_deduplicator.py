import hashlib
import string
import regex as re

from typing import Callable
from datasets import Dataset

from aidp.ops.base_op import Deduplicator


class TextExactHashDeduplicator(Deduplicator):
    """
    Deduplicator to deduplicate samples using exact matching.
    
    Example Code
    ```python
    op = TextExactHashDeduplicator(lowercase=False, ignore_non_character=False)
    dataset, _ = op.process(dataset)
    ```
    """
    
    def __init__(self, text_map: Callable[[dict], str], lowercase: bool = False, ignore_non_character: bool = False):
        """
        Initialization method.

        Args:
            text_map: callable function to extract text from sample
            lowercase: Whether to convert sample text to lower case
            ignore_non_character: Whether to ignore non-alphabet characters, including whitespaces, digits, and punctuations
        """
        super().__init__(text_map=text_map)
        self.lowercase = lowercase
        self.remove_non_character_regex = (
            re.compile(f"\s+|\d+|[{re.escape(string.punctuation)}]") if ignore_non_character else None
        )
    
    def compute_hash(self, sample):
        """
        Compute md5 hash values for the sample.
        
        Args:
            sample: input sample
        
        Returns:
            sample with md5 hash value.
        """
        # check if it's computed already
        if 'hash' in sample:
            return sample

        # process text
        text = self.get_text(sample)
        if self.lowercase:
            text = text.lower()
        if self.remove_non_character_regex:
            text = self.remove_non_character_regex.sub("", text)

        def _get_hash(txt):
            return hashlib.md5(txt.strip().encode("utf-8")).hexdigest()

        sample['hash'] = _get_hash(text)
        return sample
    
    def process(self, dataset):
        """
        Deduplicate samples based on text.

        Args:
            dataset: input dataset
        
        Returns:
            deduplicated dataset and the sampled duplicate pairs.
        """
        # no need to deduplicate because too few samples
        if len(dataset) <= 1:
            return dataset, {}
        
        # compute hash
        dataset = dataset.map(self.compute_hash)

        dup_hashes = None

        def _filter_dup_helper(sample, hashes):
            hash = sample['hash']
            if hash in hashes:
                return False
            else:
                hashes.add(hash)
                return True

        hashes = set()
        dup_pairs = {hash_v: [] for hash_v in dup_hashes} if dup_hashes else {}
        dataset = dataset.filter(
            _filter_dup_helper, fn_kwargs=dict(hashes=hashes), load_from_cache_file=True
        )
        return dataset


def deduplicate_by_text_hash(
    dataset: Dataset, 
    text_map: Callable[[dict], str] = None, 
    lowercase: bool = False, 
    ignore_non_character: bool = False
) -> Dataset:
    """
    Deduplicate samples in the dataset using exact matching.

    Args:
        dataset: input dataset
        text_map: callable function to extract text from sample
        lowercase: Whether to convert sample text to lower case
        ignore_non_character: Whether to ignore non-alphabet characters, including whitespaces, digits, and punctuations
        
    Returns:
        deduplicated dataset.
    """
    deduplicator = TextExactHashDeduplicator(
        text_map=text_map, 
        lowercase=lowercase, 
        ignore_non_character=ignore_non_character
    )
    return deduplicator.process(dataset)
