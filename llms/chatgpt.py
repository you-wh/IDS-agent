from .utils import Tool, OpenaiLLMsApi


class KimiTool(Tool):
    def __init__(self, name, description, required_arguments: list, arguments, tool_call):
        super().__init__()
        self.name = name
        self.description = description
        self.required_arguments = required_arguments
        self.arguments = arguments
        self.tool_call = tool_call

    def forward(self, *args, **kwargs):
        return self.tool_call(*args, **kwargs)

    def _get_prompts(self):
        arguments = dict()
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "required": self.required_arguments,
                    "properties": arguments
                }
            }
        }


class ChatGPT(OpenaiLLMsApi):
    def initialize(self, api_key: str, base_url: str = None, base_option=None):
        super().__init__(api_key, base_url, base_option)

    def get_content(self, completion):
        return completion.choices[0].message.content

    def get_message(self, completion):
        return completion.choices[0].message
