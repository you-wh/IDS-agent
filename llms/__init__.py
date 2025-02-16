from utils import LLMsBase
from .chatgpt import ChatGPT

llm_list = {
    'openai': ChatGPT
}


def build_gpt(llm_model, api_key, base_url=None, base_option=None) -> LLMsBase:
    return llm_list[llm_model](api_key, base_url, base_option)


__all__ = ['build_gpt']
