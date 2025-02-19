import csv
import heapq
import os
from abc import abstractmethod, ABCMeta, ABC

import yaml
from openai import OpenAI
from pydantic import BaseModel


def properties_parser(properties):
    arguments = {}
    for key, item in properties.items():
        if item['type'] == 'ENVERSION':
            arguments[key] = os.environ[item['content']]
        elif item['type'] == 'TEXT':
            arguments[key] = item['content']
    return arguments


def build_arguments(histories, prompt, prompt_relation):
    arguments = {}
    for argument in prompt['properties']:
        arguments[argument] = histories[prompt_relation[argument]]
    return arguments


def count_csv_n_rows(filename):
    with open(filename, newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        row_count = sum(1 for _ in reader)
    return row_count


def read_yaml(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, 'r') as f:
        res = yaml.load(f, Loader=yaml.Loader)
    return res


def get_system_prompt(cfg):
    prompt_description = cfg['prompts-description']
    return prompt_description['system'], prompt_description['prompt']


class LLMSelfAdaptiveException(Exception):
    def __init__(self, msg):
        self.msg = msg

    def __str__(self):
        return self.msg


class KMaxWindow:
    def __init__(self, k):
        self.k = k
        self.heap = []

        self.max = None

    def top(self):
        return self.max

    def add(self, value):
        if len(self.heap) < self.k:
            heapq.heappush(self.heap, value)
        else:
            if value > self.heap[0]:
                heapq.heapreplace(self.heap, value)

        if self.max is None or self.max < value:
            self.max = value

    def get_max_k(self):
        return sorted(self.heap, reverse=True)


class BaseOutputFormat(BaseModel):
    thought: str
    action: str
    action_input: str


class Message(metaclass=ABCMeta):
    def get_prompts(self):
        return self._get_prompts()

    @abstractmethod
    def _get_prompts(self):
        raise NotImplementedError


class Tool(Message, metaclass=ABCMeta):
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    @abstractmethod
    def forward(self, *args, **kwargs):
        raise NotImplementedError


class SystemMessage(Message):
    def __init__(self, role, content, **kwargs):
        self.role = role
        self.content = content
        self.kwargs = kwargs

    def _get_prompts(self):
        return {
            'role': self.role,
            'content': self.content,
            **self.kwargs
        }


class ArgumentMessage(Message):
    def _get_prompts(self):
        return {
            self.name: {
                'type': self.type_name,
                'description': self.description
            }
        }

    def __init__(self, name, type_name, description):
        self.name = name
        self.type_name = type_name
        self.description = description


class MessagesWrapper:
    def __init__(self, messages: list[Message] = None):
        self._messages = messages

        if self._messages is None:
            self._messages = []

    def append(self, message: Message):
        self._messages.append(message)

    def extend(self, messages: list[Message]):
        self._messages.extend(messages)

    def get_messages(self):
        return self._messages

    def get_prompts(self):
        if self._messages is not None:
            res = []
            for message in self._messages:
                res.append(message.get_prompts())
            return res
        return None


class MessagesDict(MessagesWrapper):
    def __init__(self, messages: list[Message] = None):
        super().__init__(messages)

    def get_prompts(self):
        if self._messages is not None:
            res = {}
            for message in self._messages:
                res.update(message.get_prompts())
            return res
        return None


class ToolsManager:
    def __init__(self, tools: dict[str, Tool] = None):
        self._tools = tools

    def get_tool(self, tool_id):
        if self._tools is not None:
            if tool_id in self._tools:
                return self._tools[tool_id]
        return None

    def get_prompts(self):
        if self.is_exist_any_tools():
            res = []
            for tool in self._tools.values():
                res.append(tool.get_prompts())
            return res
        return None

    def is_exist_any_tools(self):
        if self._tools is not None:
            return len(self._tools.values()) > 0
        return False


class LLMsBase(metaclass=ABCMeta):
    def __call__(self, prompts: Message | list[Message] | MessagesWrapper, other_option: dict = None):
        return self.get_message(self.answer(prompts, other_option))

    def answer(self, prompts: Message | list[Message] | MessagesWrapper, other_option: dict = None):
        if not isinstance(prompts, list):
            prompts = [prompts]
        if not isinstance(prompts, MessagesWrapper):
            prompts = MessagesWrapper(prompts)
        request_message = self._pack_context(prompts)
        if other_option is not None:
            request_message.update(other_option)
        return self.create_chat(**request_message)

    @abstractmethod
    def get_message(self, completion):
        raise NotImplementedError('get_message is not implemented')

    @abstractmethod
    def get_content(self, completion):
        raise NotImplementedError('get_content is not implemented')

    @abstractmethod
    def _pack_context(self, prompts: MessagesWrapper):
        raise NotImplementedError('_pack_context is not implemented')

    @abstractmethod
    def create_chat(self, **request_message):
        raise NotImplementedError('create_chat is not implemented')


class OpenaiLLMsApi(LLMsBase, ABC):
    def __init__(self, api_key: str, base_url: str, base_option):
        super().__init__()
        if base_url is None:
            self.client = OpenAI(
                api_key=api_key
            )
        else:
            self.client = OpenAI(
                api_key=api_key,
                base_url=base_url
            )

        self.base_option = base_option
        if self.base_option is None:
            self.base_option = {}

    def create_chat(self, **request_message):
        return self.client.chat.completions.create(**request_message)

    def _pack_context(self, prompts):
        prompts = prompts.get_prompts()

        res = self.base_option.copy()
        res['messages'] = prompts
        return res
