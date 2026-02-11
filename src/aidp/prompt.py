import aidp
import re
import inspect

from jinja2 import Template
from textwrap import dedent
from types import FunctionType


TOOL_INFO_PROMPT = Template("""\
## Capabilities
- You can utilize pre-defined tools in any code lines from 'Available Tools'
  in the form of a Python class or function.
- You can freely combine the use of any other public packages,
  like scikit-learn, NumPy, pandas, etc.

## Available Tools:
Each tool is described in JSON format. When you call a tool, import the tool at first.

{% for tool in tool_schemas %}
<<< START: {{tool.name}} >>>
导入方式：`from aidp import {{tool.name}}`
{{ tool.name }}{{ tool.signature }}
{{tool.description | indent(4, True)}}
<<< END: {{tool.name}} >>>
{%- endfor %}
""")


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


def get_tool_info():
    tool_schemas = [make_schema(getattr(aidp, name)) for name in aidp.__all__]
    tool_info = TOOL_INFO_PROMPT.render(tool_schemas=tool_schemas)
    return tool_info


if __name__ == "__main__":
    tool_info = get_tool_info()
    print(tool_info)
    