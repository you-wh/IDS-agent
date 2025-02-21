import json
import re
from abc import ABCMeta, abstractmethod
from functools import partial

from pydantic import BaseModel

from llms import SystemMessage, LLMsBase
from memory import Session, LTMDataStructure
from utils import get_system_prompt, LLMSelfAdaptiveException


class _Result(BaseModel):
    type: str
    score: int


class _Format(BaseModel):
    thought: str
    result: list[_Result]


def get_top_k(collections, top_k, rule=lambda item: item[1]):
    return sorted(collections, key=rule, reverse=True)[:top_k]


def extract_res(text: str):
    text = text.replace('*', '')
    # pattern = r'Intrusion Type: (?P<intrusion_type>[a-zA-Z ]+) \(Confidence: (?P<confidence>[0-9\.]+)\)'
    pattern = re.compile('[Ii]ntrusion [Tt]ype: ?([a-zA-Z _]+) ?\([Cc]onfidence: ?([0-9.]+)\)')
    res = pattern.findall(text)
    if len(res) == 0:
        raise LLMSelfAdaptiveException('Return format error. Please reply strictly according to the format.')
    return res


class BaseClassifier(metaclass=ABCMeta):
    def __call__(self, data, top_k):
        return self.classify(data, top_k)

    @abstractmethod
    def classify(self, data, top_k):
        raise NotImplementedError


class LLMClassification(BaseClassifier):
    def __init__(self, temperature, llm, system, prompt):
        self.temperature = temperature
        self.llm = llm

        self.ids_prompt = prompt
        self.llm_classifier_session = Session([SystemMessage('system', system)])

    def classify(self, data, top_k):
        question = self.ids_prompt['content']
        if self.ids_prompt['if-format']:
            argument = {self.ids_prompt['properties'][0]: data}
            if isinstance(data, dict):
                argument[self.ids_prompt['properties'][0]] = json.dumps(data)
            question = question.format(**argument)
        question = SystemMessage('user', question)

        res = {}
        for _ in range(3):
            self.llm_classifier_session.clear_history()
            self.llm_classifier_session.add_message(question)

            while True:
                response = self.llm.get_content(
                    self.llm.answer(self.llm_classifier_session.get_prompts(),
                                    {'temperature': self.temperature}))
                try:
                    cur = extract_res(response)
                    for item in cur:
                        type_n = item[0]
                        cond = float(item[1])
                        res[type_n] = cond if type_n not in res else max(cond, res[type_n])
                    break
                except LLMSelfAdaptiveException as e:
                    print(e)

                    self.llm_classifier_session.add_message(SystemMessage('assistant', response))
                    self.llm_classifier_session.add_message(SystemMessage('user', str(e)))
        self.llm_classifier_session.clear_history()
        return get_top_k(list(res.items()), top_k)


def exec_llm_classification(temperature, llm, cfg, data, top_k):
    systems, prompts = get_system_prompt(cfg)
    llm_c = LLMClassification(temperature, llm, systems['IDS-detection-system'], prompts['IDS-detection'])
    return llm_c(data, top_k)


model_list = {
    'role-temperature-0': partial(exec_llm_classification, 0),
    'role-temperature-0.1': partial(exec_llm_classification, 0.1),
    'role-temperature-0.2': partial(exec_llm_classification, 0.2),
    'role-temperature-0.3': partial(exec_llm_classification, 0.3)
}

model_name_list = list(model_list.keys())


def classification(llm: LLMsBase, cfg, model_name, data, state: LTMDataStructure):
    res = model_list[model_name](llm, cfg, data, cfg['top-k'])
    assert isinstance(res, list)

    res = ','.join(list(f'Intrusion Type: {item[0]} (Confidence: {item[1]})' for item in res))
    res = f'{model_name} predictions: [{res}]'
    if 'predictions' not in state.y or state.y['predictions'] is None:
        state.y['predictions'] = []
    state.y['predictions'].append(res)
    return res
