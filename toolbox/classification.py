import json
import re
from abc import ABCMeta, abstractmethod

from pydantic import BaseModel

from memory import Session, LTMDataStructure
from utils import SystemMessage, LLMsBase


class _Result(BaseModel):
    type: str
    score: int


class _Format(BaseModel):
    thought: str
    result: list[_Result]


def extract_res(text: str):
    text = text.replace('*', '')
    # pattern = r'Intrusion Type: (?P<intrusion_type>[a-zA-Z ]+) \(Confidence: (?P<confidence>[0-9\.]+)\)'
    pattern = r'Intrusion Type: [a-zA-Z ]+ \(Confidence: [0-9\.]+\)'
    return ','.join(re.findall(pattern, text))


class BaseClassifier(metaclass=ABCMeta):
    def __call__(self, data):
        return self.classify(data)

    @abstractmethod
    def classify(self, data):
        raise NotImplementedError


class LLMClassification(BaseClassifier):
    def __init__(self, temperature, llm, cfg):
        self.temperature = temperature
        self.llm = llm

        prompts = cfg['prompts-description']
        systems = prompts['system']

        self.ids_prompt = prompts['prompt']['IDS-detection']
        self.llm_classifier_session = Session([SystemMessage('system', systems['IDS-detection-system'])])

    def classify(self, data):
        question = self.ids_prompt['content']
        if self.ids_prompt['if-format']:
            argument = {self.ids_prompt['properties'][0]: data}
            if isinstance(data, dict):
                argument[self.ids_prompt['properties'][0]] = json.dumps(data)
            question = question.format(**argument)
        question = [SystemMessage('user', question)]
        res = []
        for _ in range(int(self.temperature * 5 + 2)):
            response = self.llm.get_content(
                self.llm.answer(self.llm_classifier_session.get_prompts() + question,
                                {'temperature': self.temperature}))
            res.append(extract_res(response))
        return res


model_list = {
    'role-temperature-0': lambda llm, cfg, data: LLMClassification(0, llm, cfg)(data),
    'role-temperature-0.1': lambda llm, cfg, data: LLMClassification(0.1, llm, cfg)(data),
    'role-temperature-0.2': lambda llm, cfg, data: LLMClassification(0.2, llm, cfg)(data),
    'role-temperature-0.3': lambda llm, cfg, data: LLMClassification(0.3, llm, cfg)(data)
}

model_name_list = list(model_list.keys())


def classification(llm: LLMsBase, cfg, model_name, data, state: LTMDataStructure):
    cur_res = model_list[model_name](llm, cfg, data)
    if isinstance(cur_res, list):
        res = []
        for idx, item in enumerate(cur_res):
            cur = f'{model_name}-{idx} predictions: {item}'
            res.append(cur)
            if 'predictions' not in state.y:
                state.y['predictions'] = []
            state.y['predictions'].append(cur)
        return '\n'.join(res)
    else:
        cur = f'{model_name} predictions: {cur_res}'
        if 'predictions' not in state.y:
            state.y['predictions'] = []
        state.y['predictions'].append(cur)
        return cur
