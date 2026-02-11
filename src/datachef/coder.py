import os
import asyncio

from jinja2 import Template
from loguru import logger
from rich.progress import track
from pathlib import Path
from typing import Optional

from datachef.config import get_settings
from datachef.utils.llm import APILLM
from datachef.utils.parser import make_schema, parse_code_block


SYSTEM_PROMPT = """你是一名 Coder。你的目标是为垂类 LLM 训练生成可执行的数据处理脚本。"""


CODE_TEMPLATE = Template("""\
# 可用的 Huggingface 训练数据集
{% for item in datasets -%}
## {{ item.dataset_id }}
{{ item.examples }}

{% endfor -%}

# 数据处理计划
{{ plan }}

# 工具信息
{{ tool_info }}

---

根据可用的 Huggingface 训练数据，数据处理计划和可以调用的工具信息，生成需要执行的数据处理脚本。
当前仅需要验证数据处理计划的可行性，计划中的训练样本数可能较大，在初始数据加载时加载 20 个样本，来保证脚本运行的高效性。
为了验证处理脚本的正确性，请再生成一个验证生成数据的脚本。

注意事项:
- 数据处理脚本应该提供数据处理的思路和调用工具的逻辑。
- 验证脚本应该验证生成的数据是否符合预期，还要验证数据处理中的核心步骤是否发挥作用。
- 使用 `load_remote_dataset` 加载数据集，加载数据集时注意传入正确的的 `name` 和 `split` 参数。
- 如果想要将 Dataset 中的 sample 转化为文本，直接 `text = str(sample)` 操作即可， 不能使用 `text = json.dumps(sample, ensure_ascii=False)`，因为 sample is not JSON serializable。
- 如果需要合并数据集，请使用 concatenate_datasets([a, b, c]) (导入: from datasets import concatenate_datasets)。合并多个数据集时，需要注意它们的 features 应该是 aligned，例如，不能将 null 和 int32 的 feature 进行合并。
- 请将最后的数据处理为 `{'dialogs': [{'role': 'user', 'content': '[user content]'}, {'role': 'assistant', 'content': '[assistant content]'}]}` sharegpt 格式。可以使用 `format_to_sharegpt` 工具 (导入: from aidp import format_to_sharegpt)。
- 请把最后处理的数据保存在 data/processed/ 目录下。
- 生成代码时可以使用 `try/except` 来考虑特殊情况，例如代码 `"user": sample["prompt"].strip()` 可以在大部分情况下工作，但遇到 sample["prompt"] 为 None 时会执行失败。

按照以下格式生成两个代码块，不要回复其他内容：
```python
# data-processing code block
```

```python
# test code block
```
""")


TOOL_INFO_PROMPT = Template("""\
## Capabilities
- You can utilize pre-defined tools in any code lines from 'Available Tools'
  in the form of a Python class or function.
- You can freely combine the use of any other public packages,
  like scikit-learn, NumPy, pandas, etc.

## Available Tools:
Each tool is described in JSON format. When you call a tool, **import the tool at first**.

{% for tool in tool_schemas %}
### {{tool.name}}
导入：`from aidp import {{tool.name}}`
{{ tool.name }}{{ tool.signature }}
{{tool.description | indent(4, True)}}

{%- endfor %}
""")


AIDP_HEADER = """\
from aidp import (
    load_remote_dataset,
    format_to_sharegpt,
    deduplicate_by_text_hash,
    select_by_filter,
    select_by_score,
    select_by_random,
    generate_dataset_with_llm,
    extract_json,
    generate_text_embeddings,
    score_dataset_with_llm,
    dump_dataset,
)

"""

class APICoder:
    
    def __init__(
        self,
        model: Optional[str] = None,
        code_dir: str = '',
    ):
        settings = get_settings()
        self.model = model or settings.coder_default_model
        if not self.model:
            raise ValueError("Coder model is not set. Provide model or set coder_default_model.")
        self.code_dir = code_dir
        self.llm = APILLM(
            model=self.model,
            max_concurrency=24,
            max_tokens=16384,
            temperature=0.6,
            try_num=3,
        )
        import aidp
        tool_schemas = [make_schema(getattr(aidp, name)) for name in aidp.__all__]
        self.tool_info = TOOL_INFO_PROMPT.render(tool_schemas=tool_schemas)
        
    async def generate_code_async(self, id, datasets, plan: str):
        # set save path
        save_dir = f"{self.code_dir}/{id}"
        syn_code_path = Path(f'{save_dir}/syn_code.py')
        syn_test_path = Path(f'{save_dir}/syn_test.py')
        
        # resume
        if syn_code_path.exists() and syn_test_path.exists():
            syn_code_content = syn_code_path.read_text(encoding="utf-8")
            syn_test_content = syn_test_path.read_text(encoding="utf-8")
            response = f"```python\n# data-processing code block\n{syn_code_content}\n```\n\n```python\n# test code block\n{syn_test_content}\n```"
            return id, plan, response
        
        # generate
        user_prompt = CODE_TEMPLATE.render(datasets=datasets, plan=plan, tool_info=self.tool_info)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
        try:
            response = await self.llm(messages)
            blocks = parse_code_block(response)
        except Exception as e:
            logger.warning(f"Exception: {e}")
            response = ""
            blocks = []
        
        # save
        os.makedirs(save_dir, exist_ok=True)
        for block in blocks:
            if 'data-processing code block' in block:
                syn_code_path.write_text(AIDP_HEADER + block.strip() + "\n", encoding="utf-8")
            elif 'test code block' in block:
                syn_test_path.write_text(block.strip() + "\n", encoding="utf-8")
        return id, plan, response
    
    async def generate_code_list_async(self, plan_list):
        tasks = [self.generate_code_async(id=item['id'], datasets=item['datasets'], plan=item['response']) for item in plan_list]
        results = []
        for fut in track(asyncio.as_completed(tasks), total=len(tasks), description="Generating code..."):
            id, plan, response = await fut
            results.append({"id": id, "plan": plan, "code": response})
        return results
    
    def generate_code_list(self, plan_list: list):
        return asyncio.run(self.generate_code_list_async(plan_list))
