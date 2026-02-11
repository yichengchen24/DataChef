import inspect
import re
import json

from textwrap import dedent
from types import FunctionType


def make_schema(fn_obj: FunctionType) -> dict:
    """Converts a function's docstring into a schema dictionary.

    Args:
        fn_obj: The function object.

    Returns:
        A dictionary representing the schema of the function's docstring.
        - 'type': 函数类型 ('function' or 'async_function').
        - 'name': 函数名称
        - 'module': 函数所在模块
        - 'description': 函数描述
        - 'signature': 函数签名
    """
    signature = inspect.signature(fn_obj)

    docstring = dedent(fn_obj.__doc__ or "")

    overall_doc, sep, args_doc = docstring.partition('Args:')
    docstring = re.sub(r'\s+', ' ', overall_doc).strip()
    if sep:
        docstring += '\n\nArgs:\n' + dedent(args_doc).strip('\n')

    function_type = "function" if not inspect.iscoroutinefunction(fn_obj) else "async_function"

    return {
        "name": fn_obj.__qualname__,
        "module": fn_obj.__module__,
        "type": function_type,
        "description": docstring,
        "signature": str(signature),
    }


def parse_nonthink_response(text: str) -> str:
    m = re.search(r'</think>\s*(.*)', text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def parse_code_block(response: str):
    blocks = []
    
    start_pattern = re.compile(r'(?m)^[ \t]*```python[ \t]*\r?\n')
    
    # for match in re.finditer(r'```python', response):
    for match in start_pattern.finditer(response):
        start_pos = match.end()
        
        # next_python = response.find('```python', start_pos)
        # search_end = next_python if next_python != -1 else len(response)
        next_match = start_pattern.search(response, start_pos)
        search_end = next_match.start() if next_match else len(response)
        
        last_end = -1
        for end_match in re.finditer(r'```', response[start_pos:search_end]):
            end_pos = start_pos + end_match.start()
            after = end_pos + len('```')
            if after >= len(response) or response[after] in ['\n', '\r']:
                last_end = end_pos
        
        if last_end != -1:
            content = response[start_pos:last_end].rstrip('\n\r ')
            blocks.append(content)
    
    return blocks


def parse_judgment(judgment_str: str) -> str:
    # First try to find the exact \boxed{letter} pattern
    boxed_matches = re.findall(r'boxed{([A-E])}', judgment_str)
    if boxed_matches:
        return boxed_matches[-1]
    
    # Directly return the judgment if it is A, B, C, D, or E
    if judgment_str in ["A", "B", "C", "D", "E"]:
        return judgment_str
    else:
        final_judgment_str = judgment_str.split("Final Judgment:")[-1]
        matches = re.findall(r'\(([A-E])\)*', final_judgment_str)
        if matches:
            return matches[-1]
        matches = re.findall(r'([A-E])', final_judgment_str)
        if matches:
            return matches[-1]
        return ""


def parse_dataset(text: str):
    pattern = r"## 训练数据\s*(\[[\s\S]*?\])"
    match = re.search(pattern, text)
    if not match:
        return None

    json_str = match.group(1)

    try:
        data_list = json.loads(json_str)
        return data_list
    except json.JSONDecodeError as e:
        return None


def parse_cfg(dataset_id: str, key: str):
    name = None
    split = None
    for part in key.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            k = k.strip().lower()
            v = v.strip()
            if k in ("name", "config", "config_name"):
                name = None if v.lower() in ("default", "none", "") else v
            elif k == "split":
                split = v
    return {"dataset_id": dataset_id, "name": name, "split": split}
