import json
import re

from pydantic import BaseModel

from memory import Session
from utils import SystemMessage, LLMsBase


class _Result(BaseModel):
    type: str
    score: int


class _Format(BaseModel):
    thought: str
    result: list[_Result]


def extract_res(text: str):
    if 'N/A' in text:
        return 'N/A'
    text = text.replace('**Answer:**', 'Answer:')
    pattern = r'Answer: Intrusion Type: (?P<intrusion_type>[a-zA-Z ]+) \(Confidence: (?P<confidence>[0-9\.]+)\)'
    matches = re.finditer(pattern, text)
    res = []
    for match in matches:
        res.append({
            'Intrusion Type': match.group('intrusion_type'),
            'Confidence': match.group('confidence')
        })
    return res


def classification(llm: LLMsBase, cfg, data):
    prompts = cfg['prompts_description']
    systems = prompts['system']
    ids_prompt = prompts['prompt']['IDS-detection']

    question = ids_prompt['content']
    if ids_prompt['if_format']:
        argument = {ids_prompt['properties'][0]: json.dumps(data)}
        question = question.format(**argument)
    llm_classifier_session = Session([SystemMessage('system', systems['IDS-detection-system'])],
                                     [SystemMessage('user', question)])
    response = llm.get_content(llm.answer(llm_classifier_session.get_prompts()))
    return extract_res(response)
