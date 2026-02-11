import asyncio

from rich.progress import track
from typing import List, Optional
from loguru import logger
from jinja2 import Template

from datachef.config import get_settings
from datachef.utils.llm import APILLM


SYSTEM_PROMPT = """你是一名 Planner，你的目标是为训练垂类 LLM 设计数据处理计划，该计划用于指导后续的代码生成和数据生产。"""


PLAN_TEMPLATE = Template("""\
# 任务描述
{{ task_description }}

# 测试数据 (Benchmark)
## {{ benchmark.name }}
{{ benchmark.description }}

# 可用的 Huggingface 训练数据集
{% for item in datasets -%}
## {{ item.dataset_id }}
{{ item.examples }}

{% endfor -%}

---

根据任务描述、测试数据 (Benchmark) 和可用的 Huggingface 训练数据集，设计一个可行的 **数据处理计划**，内容包括: 
(1) 从可用的 Hugging Face 训练数据集中选择合适的作为原始数据；
(2) 数据处理流程: 将选择的原始数据处理为 SFT 训练数据。
数据处理计划将用于指导代码生成和数据生产，因此请确保详尽、具备实际可行性，并避免模糊、似是而非或无意义的陈述。
一个优质的 SFT 数据集应该是 **高质量(样本准确无噪声)**， **多样性(覆盖多样的目标)**，**相关性(与目标垂直领域高度相关)**的。 

注意事项:
- 在可用的 Huggingface 数据集中选择适合且常用的，优先选择信息较完整、各字段含义明确、与实验目标相符的数据集。**禁止将 测试数据 (Benchmark) 用于训练**。不要使用未提供的 Huggingface 数据集、split 或者 configuration。
- 计划数据处理流程时，要依据给定数据集的信息进行设计，不要对数据集内容进行猜测。
- 在构造训练数据时，输入输出应当能够组成合理的问答对话，如果数据中存在与输出有关的上下文信息，应当在构造方案中设计方法，将上下文以合理的方式嵌入输入。如果测试数据 (Benchmark) 中的对话有特殊形式（如选择、填空、格式限制），那么在构造数据时，注意对齐测试数据任务格式。
- 将数据最终处理为能直接用于模型训练的对话格式: 
  {"dialogs": [{"role": "user", "content": "user 内容"}, {"role": "assistant", "content": "assistant 内容"}]}
- 计划数据处理流程时，可以灵活使用 LLM 推理服务，包括但不限于从异构数据源提取构造指令数据、利用 LLM 进行数据增强和合成、对样本进行指令评估或者打标等。明确说明 LLM prompt 构造方式。

按照以下格式生成数据处理计划，不要回复其他内容：
## 训练数据
[
    {"dataset_id": "准确的 dataset_id", "split": "需要加载的 split", "name": "需要加载的 configuration name", "sample_num": "需要加载的样本数量", "reason": "选择该数据集的原因"},
    ...
]

## 数据处理流程
[数据处理流程]
""")

    
class APIPlanner:
    
    def __init__(
        self,
        model: Optional[str] = None,
        parse_reasoning: bool = False,
    ):
        settings = get_settings()
        self.model = model or settings.planner_default_model
        if not self.model:
            raise ValueError("Planner model is not set. Provide model or set planner_default_model.")
        self.parse_reasoning = parse_reasoning
        self.llm = APILLM(
            model=self.model,
            parse_reasoning=parse_reasoning,
            max_concurrency=32,
            max_tokens=20480,
            try_num=3,
        )
        
    def build_input(self, input: dict) -> List:
        user_content = PLAN_TEMPLATE.render(task_description=input['task']['description'], benchmark=input['task']['benchmark'], datasets=input['datasets'])
        # logger.info(user_content)
        return [{
            "role": "system",
            "content": SYSTEM_PROMPT,
        }, {
            "role": "user",
            "content": user_content
        }]
    
    async def plan_async(
        self,
        idx: int,
        input: dict,
    ):
        if self.parse_reasoning:
            try:
                reasoning, response = await self.llm(self.build_input(input))
            except Exception as e:
                logger.warning(e)
                reasoning, response = "", ""
        else:
            reasoning = ""
            try:
                response = await self.llm(self.build_input(input))
            except Exception as e:
                logger.warning(e)
                response = ""
        return idx, reasoning, response
    
    async def plan_list_async(
        self,
        input_list: list,
    ):
        tasks = [self.plan_async(input['id'], input) for input in input_list]
        results = []
        for fut in track(asyncio.as_completed(tasks), total=len(tasks), description="Generating Plan..."):
            idx, reasoning, response = await fut
            results.append({"id": idx, "reasoning": reasoning, "response": response})
        return results
    
    def plan_list(
        self,
        input_list: List[dict],
    ):
        return asyncio.run(self.plan_list_async(input_list))
    
