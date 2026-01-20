from collections.abc import Callable

# 调整为 Langflow 1.6.6 的导入路径
from langflow.custom import Component
from langflow.custom.utils import get_function
from langflow.inputs import CodeInput
from langflow.schema import Data, Message
from langflow.template.field.base import Output

import logging

logger = logging.getLogger(__name__)


class PythonFunctionComponent(Component):
    display_name = "Python Function"
    description = "Define and execute a Python function that returns a Data object or a Message."
    icon = "Python"
    name = "PythonFunction"
    legacy = True  # 如果不需要可以移除

    # Langflow 1.6.6 使用 fields 而不是 inputs
    fields = {
        "function_code": CodeInput(
            name="function_code",
            display_name="Function Code",
            info="The code for the function.",
            required=True,
        ),
    }

    outputs = [
        Output(
            name="function_output",
            display_name="Function Callable",
            method="get_function_callable",
        ),
        Output(
            name="function_output_data",
            display_name="Function Output (Data)",
            method="execute_function_data",
            output_types=["Data"],
        ),
        Output(
            name="function_output_str",
            display_name="Function Output (Message)",
            method="execute_function_message",
            output_types=["Message"],
        ),
    ]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.function_code = kwargs.get("function_code", "")

    def get_function_callable(self) -> Callable:
        function_code = self.function_code
        self.status = function_code
        return get_function(function_code)

    def execute_function(self):
        function_code = self.function_code

        if not function_code:
            return "No function code provided."

        try:
            func = get_function(function_code)
            return func()  # 无参数调用
        except Exception as e:
            logger.debug("Error executing function", exc_info=True)
            return f"Error executing function: {e}"

    def execute_function_data(self) -> list[Data]:
        results = self.execute_function()
        results = results if isinstance(results, list) else [results]

        data_list = []
        for x in results:
            if isinstance(x, str):
                data_list.append(Data(text=x))
            elif isinstance(x, dict):
                # 处理字典，可能是原来的 dotdict
                data_list.append(Data(**x))
            elif isinstance(x, Data):
                data_list.append(x)
            else:
                # 其他类型转换为字符串
                data_list.append(Data(text=str(x)))

        return data_list

    def execute_function_message(self) -> Message:
        results = self.execute_function()
        results = results if isinstance(results, list) else [results]
        results_list = [str(x) for x in results]
        results_str = "\n".join(results_list)
        return Message(text=results_str)