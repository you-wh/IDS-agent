from pydantic import BaseModel

from utils import SystemMessage, LLMsBase


class _Result(BaseModel):
    type: str
    score: int


class _Format(BaseModel):
    thought: str
    result: list[_Result]


def classification(llm: LLMsBase, data):
    messages = [SystemMessage('developer', '...'), SystemMessage('user', 'data format')]
    response = llm.answer(messages, {
        'output_format': _Format
    })
    return response['result']
