import re
import json
import asyncio

from rich.progress import track
from typing import Optional, Callable, List
from datasets import Dataset

from aidp.config import settings
from aidp.utils.llm import APILLM
from aidp.ops.base_op import Generator


class LLMGenerator(Generator):
    """
    Generate question and answer pairs from sample using LLMs.
    注意，受限于 LLM 推理的速度限制，请注意传入 dataset 的大小 (不超过 10000 条样本)，如果 dataset 过大，可以先进行选择。
    """

    DEFAULT_SYSTEM_PROMPT = (
        "请根据下面的【文本】生成问题和答案。\n"
        "按照以下格式输出：\n"
        "User: 生成的问题\n"
        "Assistant: 生成的答案\n"
    )

    def __init__(
        self,
        model_name: str,
        text_map: Callable[[dict], str],
        llm_prompt: str,
        parse_output: Optional[Callable[[str, dict], List[dict]]],
    ):
        """
        Initialization Method。
        
        Args:
            text_map (Optional[Callable[[Dict], str]]): 通过 text_map(sample) 得到 text
            llm_prompt (Optional[str]): 用于描述调用 LLM 给定的要求，并制定输出格式方便解析，注意输出格式应该与 output_pattern 一致。默认 DEFAULT_SYSTEM_PROMPT = "请根据下面的【文本】生成问题和答案。\n按照以下格式输出：\nUser: 生成的问题\nAssistant: 生成的答案\n"
            output_pattern (Optional[str]): 解析 LLM 输出为 QA 对。默认 r"User:(.*?)Assistant:(.*?)(?=User|$)"
            output_handler (Optional[Callable[[dict, list], None]]): 处理 QA 对的函数，默认将 QA 对添加到 sample['dialogs'] 中。 
            max_num: 设置的最多 QA 对的数目，默认为 None，即不设置限制
        """
        super().__init__(text_map=text_map)

        self.llm_prompt = llm_prompt
        self.parse_output = parse_output
        self.caller = APILLM(
            # model_name=settings.model_name,
            model_name=model_name,
            max_concurrency=settings.model_max_concurrency,
            max_tokens=settings.model_max_tokens,
            temperature=settings.model_temperature,
            top_p=settings.model_top_p,
            try_num=2,
        )

    def build_input(self, t) -> List[dict]:
        return [{"role": "system", "content": self.llm_prompt}, {"role": "user", "content": t}]

    async def process_single(self, idx: int, sample: dict):
        """Process single sample."""
        text = self.get_text(sample)
        try:
            raw_output = await self.caller(self.build_input(text))
            new_sample_list = self.parse_output(raw_output, sample)
        except:
            return idx, []
        return idx, new_sample_list

    async def process_async(self, dataset: Dataset) -> Dataset:
        tasks = [self.process_single(i, s) for i, s in enumerate(dataset)]
        results = []
        for fut in track(asyncio.as_completed(tasks), total=len(tasks)):
            idx, new_sample_list = await fut
            results.append((idx, new_sample_list))
        results.sort(key=lambda x: x[0])
        flat = [x for _, lst in results for x in lst]
        return Dataset.from_list(flat)

    def process(self, dataset: Dataset):
        """
        根据 system prompt，对 Dataset 的 text (由 text_key 或者 text_field_map 得到) 生成 QA 对，分别赋值在 query 和 response 的 key 上。
        
        Args:
            dataset (Dataset): 需要生成 QA 对的数据集
        
        Returns:
            Dataset: 生成 QA 对的数据集
                query: List[str]
                response: List[str]
        """
        return asyncio.run(self.process_async(dataset))


def extract_json(text: str) -> list | dict | None:
    # Regular expression pattern to find JSON content between ```json and ```
    json_pattern = r"```json(.*?)```"
    matches = re.findall(json_pattern, text, re.DOTALL)

    if not matches:
        # Fallback: Try to use the raw text.
        matches = [text]

    for json_string in matches:
        json_string = json_string.strip()
        try:
            parsed_json = json.loads(json_string)
            return parsed_json
        except json.JSONDecodeError:
            # Attempt to fix common JSON issues
            try:
                # Remove invalid control characters
                json_string_clean = re.sub(r"[\x00-\x1F\x7F]", "", json_string)
                parsed_json = json.loads(json_string_clean)
                return parsed_json
            except json.JSONDecodeError:
                continue  # Try next match

    return None  # No valid JSON found


def generate_dataset_with_llm(
    dataset: Dataset,
    system_prompt: str,
    response_parser: Callable[[str, dict], List[dict]],
) -> Dataset:
    """
    Generate samples according to given dataset.

    Note: Limited by the inference speed, please limit the size of input dataset smaller than 10000.
    You can use `select_by_random` to sample the dataset at first.
    
    Args:
        dataset (Dataset): The input dataset.
        system_prompt (str): The system prompt to generate the llm prompt. You need to describe the response format that LLM need to follow.
        response_parser (Callable): The function to parse the llm response. input `response` (llm response) and `raw_sample` (original sample dict), output a list of parsed sample dict. If the output list longer than 1, generate more than one samples from the given raw sample.
    
    Returns:
        Dataset: The generated dataset.
        
    Example:

    ```python
    from aidp import generate_dataset_with_llm, extract_json

    # Assume the dataset is a news dataset and we need to generate sample according to `content` field.
    SYSTEM_PROMPT = '''
    Read the `content` field provided by user.
    You need to ask a question and give the corresponding answer according to the news content.
    Your answer must be in JSON format as below, DO NOT reply any other content:
    ```json
    {"question": "[question content]", "answer": "[answer content]"}
    ```
    '''

    def response_parser(response: str, raw_sample: dict) -> list:
        parsed = extract_json(response)
        if parsed is not None:
            # Construct the final sample from the LLM response and the raw sample data.
            user = f'{raw_sample["content"]}\\nAccording to the above news content, answer the question: {parsed["question"]}'
            assistant = parsed['answer']
            return [dict(user=user, assistant=assistant)]
        else:
            return []

    # The new dataset will contains `user` and `assistant` field.
    new_dataset = generate_dataset_with_llm(dataset, system_prompt=SYSTEM_PROMPT, response_parser=response_parser)
    ```

    Note: You need to describe the required response format to parse in the `system_prompt`.
    Recommend to require JSON format response and use `extract_json` function to parse the response.
    """
    op = LLMGenerator(
        model_name='qwen3-next-80b',
        text_map=lambda x: str(x),
        llm_prompt=system_prompt,
        parse_output=response_parser,
    )
    return op.process(dataset)
