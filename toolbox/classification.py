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

    gather_systems = ['IDS-detection-system']
    gather_prompts = ['IDS-detection']
    res = {}
    for idx, (system, prompt) in enumerate(zip(gather_systems, gather_prompts)):
        ids_prompt = prompts['prompt'][prompt]

        question = ids_prompt['content']
        if ids_prompt['if_format']:
            argument = {ids_prompt['properties'][0]: data}
            if isinstance(data, dict):
                argument[ids_prompt['properties'][0]] = json.dumps(data)
            question = question.format(**argument)
        llm_classifier_session = Session([SystemMessage('system', systems['IDS-detection-system'])],
                                         [SystemMessage('user', question)])
        response = llm.get_content(llm.answer(llm_classifier_session.get_prompts()))
        res[f'role{idx}'] = extract_res(response)
    return res
