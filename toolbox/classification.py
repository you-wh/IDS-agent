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
    gather = zip(gather_systems, gather_prompts)
    other_options = [{'temperature': 0}, {'temperature': 0.1}, {'temperature': 0.2}, {'temperature': 0.3}]

    res = {}
    for r_idx, other_option in enumerate(other_options):
        for idx, (system, prompt) in enumerate(gather):
            ids_prompt = prompts['prompt'][prompt]

            question = ids_prompt['content']
            if ids_prompt['if_format']:
                argument = {ids_prompt['properties'][0]: data}
                if isinstance(data, dict):
                    argument[ids_prompt['properties'][0]] = json.dumps(data)
                question = question.format(**argument)
            llm_classifier_session = Session([SystemMessage('system', systems['IDS-detection-system'])],
                                             [SystemMessage('user', question)])
            response = llm.get_content(llm.answer(llm_classifier_session.get_prompts(), other_option))
            res[f'role-{r_idx}-{idx}'] = extract_res(response)
    return res
