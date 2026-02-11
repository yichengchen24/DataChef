from typing import List, Callable, Dict, Any
from datasets import Dataset
from rich.progress import track

from aidp.ops.base_op import Generator


class PreferenceGenerator(Generator):
    
    def __init__(self, query_map: Callable[[dict], str], response_map: Callable[[dict], str], ranking_fn: Callable[[str, List[str], List[str]], List[int]]):
        self.query_map = query_map
        self.response_map = response_map
        self.ranking_fn = ranking_fn

    def process_single(self, query: str, response_list: List[str], meta_info_list: List[str]):
        ranking = self.ranking_fn(query, response_list, meta_info_list)
        chosen = response_list[ranking[0]]
        rejected = response_list[ranking[-1]]
        return {"query": query, "chosen": chosen, "rejected": rejected}
    
    def process(self, dataset_list: List[Dataset], meta_info_list: List[str]) -> Dataset:
        
        # extract all queries and responses
        all_queries = []
        all_responses = []
        for dataset in dataset_list:
            queries = [self.query_map(d) for d in dataset]
            responses = [self.response_map(d) for d in dataset]
            all_queries.append(queries)
            all_responses.append(responses)
        
        # check query
        num_datasets = len(all_queries)
        num_items = len(all_queries[0])
        
        for i in range(num_items):
            query = all_queries[0][i]
            for j in range(1, num_datasets):
                assert query == all_queries[j][i], f"Query mismatch at index {i} between dataset 0 and {j}: {query} != {all_queries[j][i]}"
        
        # process
        ret = []
        for i in track(range(num_items), total=num_items, description="Generating preferences..."):
            query = all_queries[0][i]
            responses = [resp[i] for resp in all_responses]
            ret.append(self.process_single(query, responses, meta_info_list))
        print(ret)
        return Dataset.from_list(ret)


def generate_preference_dataset(
    query_map: Callable[[dict], str],
    response_map: Callable[[dict], str],
    ranking_fn: Callable[[str, List[str], List[str]], List[int]],
    dataset_list: List[Dataset],
    meta_info_list: List[str],
) -> Dataset:
    """
    Generate a preference dataset using a custom ranking function.
    
    For each query, this function compares multiple candidate responses (from different datasets) using the provided `ranking_fn`. The `ranking_fn` returns a ranking of responses based on their relative quality, allowing the function to identify the "chosen" (best) and "rejected" (worst) responses for preference modeling or reward model training.
    
    Note: Ensure that all datasets in `dataset_list` share the same set of queries, as the function checks for query consistency across datasets. 
    
    Args:
        query_map (Callable[[dict], str]): A function that extracts the "query" text from each sample, e.g., `lambda x: next((i['content'] for i in x['dialogs'] if i['role'] == 'system'), "") + next((i['content'] for i in x['dialogs'] if i['role'] == 'user'), "")` or any custom serializer that returns `str`.
        response_map (Callable[[dict], str]): A function that extracts the "response" text from each sample, e.g., `lambda x: next((i['content'] for i in x['dialogs'] if i['role'] == 'assistant'), "")`, returning `str`.
        ranking_fn (Callable[[str, List[str], List[str]], List[int]]): A custom ranking function that takes a `query`, a list of candidate `responses`, and an optional list of `meta_info_list` (e.g., model names, decoding configs), and returns a list of indices representing the ranked order of responses (best → worst).
        dataset_list (List[Dataset]): A list of datasets, each containing samples with identical queries but different responses (e.g., outputs from different models).
        meta_info_list (List[str]): Metadata for each dataset (e.g., model identifiers, prompt types, etc.), passed into the ranking function for contextual evaluation.
    
    Returns:
        Dataset: A new dataset where each sample is a dictionary with the following structure:
            - `"query"`: The original query string.
            - `"chosen"`: The highest-ranked response according to `ranking_fn`.
            - `"rejected"`: The lowest-ranked response according to `ranking_fn`.
    
    Examples:
    
    # Example1: generate preference data from four model outputs, using `score_dataset_with_llm` to evaluate each response.
    # Assume the dataset is a medical multiple choices dataset. 
    ```python
    from aidp import generate_dataset_with_llm, extract_json
    from aidp import score_dataset_with_llm
    from aidp import generate_preference_dataset
    
    # 1. Generate different outputs from different models
    SYSTEM_PROMPT = '''
    Read the `query` field provided by user.
    You need to generate a response for the `query`. Please directly provide the answer (e.g., A/B/C/D) following by detailed explanation.
    Your answer must be in JSON format as below. DO NOT reply any other content:
    ```json
    {"response": "[response content]"}
    ```
    '''
    
    def response_parser(response: str, raw_sample: dict) -> list:
        parsed = extract_json(response)
        if parsed is not None:
            # Construct the final sample from the LLM response and the raw sample data.
            id = raw_sample['id']
            query = raw_sample['query']
            response = parsed['response']
            return [dict(id=id, query=query, response=response)]
        else:
            return []
    ```
    
    model_list = ['qwen3-next-80b', 'qwen3-235b-2507', 'qwen3-next-80b-thinking', 'qwen3-235b-2507-thinking']
    dataset_list = []
    meta_info_list = []
    dataset = dataset.map(lambda example, idx: {"id": idx}, with_indices=True)  # add `id` column to the original dataset
    for model_name in model_list:
        generated_dataset = generate_dataset_with_llm(model_name, dataset, system_prompt=SYSTEM_PROMPT, response_parser=response_parser)
        dataset_list.append(generated_dataset)
        meta_info_list.append(model_name)
    
    # 2. Align dataset_list. Retain the samples that successfully generated by all models (by id).
    # 2.1 Find the common `id` across all datasets
    valid_ids = set(dataset_list[0]['id'])
    for dataset in dataset_list[1:]:
        valid_ids &= set(dataset['id'])
        
    # 2.2 Filter
    dataset_list = [
        dataset.filter(lambda example: example['id'] in valid_ids)
        for dataset in dataset_list
    ]
    
    # 3. Define ranking function. We use `score_dataset_with_llm` here.
    def ranking_fn(query: str, response_list: List[str], meta_info_list: List[str]):
        tmp = [{'query': query, 'response': resp} for resp in response_list]
        dataset = Dataset.from_list(tmp)
        evaluated_dataset = score_dataset_with_llm(
            dataset,
            query_map=lambda x: x['query'],
            response_map=lambda x: x['response'],
            task_description='微调 LLM 使其具备医疗领域的知识，能够完成医学选择题。',
            evaluation_protocol='样本回复应该 1) 有清晰、明显的答案 (例如，答案为 C)。2) 包含详细的分析和这道题目相关的丰富的知识。',
        )
        scores = []
        for i in evaluated_dataset['llm_score']:
            scores.append(float(i))
        ranking = sorted(range(len(response_list)), key=lambda i: (-scores[i], i))
        return ranking
    
    # 4. Generate the preference dataset. It will contains `query`, `chosen`, `rejected` field.
    preference_dataset = generate_preference_dataset(
        query_map=lambda x: x['query'],
        response_map=lambda x: x['response'],
        ranking_fn=ranking_fn,
        dataset_list=dataset_list,
        meta_info_list=meta_info_list,
    )
    
    # Example2: generate preference data from two model outputs. We use `meta_info` to evaluate responses, assuming the response from larger model is better.
    
    # 1. Generate different outputs from different models
    SYSTEM_PROMPT = '''
    According to the `query` field provided by user, generate a response for the `query`.
    Your answer must be in JSON format as below. DO NOT reply any other content:
    ```json
    {"response": "[response content]"}
    ```
    '''
    
    def response_parser(response: str, raw_sample: dict) -> list:
        parsed = extract_json(response)
        if parsed is not None:
            # Construct the final sample from the LLM response and the raw sample data.
            id = raw_sample['id']
            query = raw_sample['query']
            response = parsed['response']
            return [dict(id=id, query=query, response=response)]
        else:
            return []
    ```
    
    model_list = ['qwen3-8b', 'qwen3-235b-2507']
    dataset_list = []
    meta_info_list = []
    dataset = dataset.map(lambda example, idx: {"id": idx}, with_indices=True)  # add `id` column to the original dataset
    for model_name in model_list:
        generated_dataset = generate_dataset_with_llm(model_name, dataset, system_prompt=SYSTEM_PROMPT, response_parser=response_parser)
        dataset_list.append(generated_dataset)
        meta_info_list.append(model_name)
    
    # 2. Align dataset_list. Retain the samples that successfully generated by all models (by id).
    # 2.1 Find the common `id` across all datasets
    valid_ids = set(dataset_list[0]['id'])
    for dataset in dataset_list[1:]:
        valid_ids &= set(dataset['id'])
        
    # 2.2 Filter
    dataset_list = [
        dataset.filter(lambda example: example['id'] in valid_ids)
        for dataset in dataset_list
    ]
        
    # 3. Define ranking function. We use `meta_info_list` here.
    def ranking_fn(query: str, response_list: List[str], meta_info_list: List[str]):
        def model_score(model_name: str) -> float:
            name = model_name.lower()
            if '8b' in name:
                score = 1.0
            elif '32b' in name:
                score = 2.0
            elif '80b' in name:
                score = 3.0
            elif '235b' in name:
                score = 4.0
            
            if 'thinking' in name:
                score += 1.0
            
            return score
            
        scores = [model_score(meta) for meta in meta_info_list]
        ranking = sorted(range(len(response_list)), key=lambda i: (-scores[i], i))
        return ranking
    
    # 4. Generate the preference dataset. It will contains `query`, `chosen`, `rejected` field.
    preference_dataset = generate_preference_dataset(
        query_map=lambda x: x['query'],
        response_map=lambda x: x['response'],
        ranking_fn=ranking_fn,
        dataset_list=dataset_list,
        meta_info_list=meta_info_list,
    )
    """
    op = PreferenceGenerator(query_map, response_map, ranking_fn)
    return op.process(dataset_list, meta_info_list)
