from .chatgpt import ChatGPT
from .utils import LLMsBase, SystemMessage, Message, MessagesWrapper, MessagesDict

llm_list = {
    'openai': ChatGPT
}


def build_llm(llm_model, api_key, base_url=None, base_option=None) -> LLMsBase:
    return llm_list[llm_model](api_key, base_url, base_option)


__all__ = ['build_llm', 'LLMsBase', 'ChatGPT',
           'SystemMessage', 'Message', 'MessagesWrapper',
           'MessagesDict']
