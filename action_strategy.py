import json

from memory import LTMDataStructure
from toolbox import data_extraction, preprocessing, classification, long_term_memory_retrieval, knowledge_retrieval, \
    aggregation as e_aggregation
from utils import LLMSelfAdaptiveException

main_llm = 'xiaoai'


def input_covert_json(action_input):
    try:
        return json.loads(action_input)
    except:
        raise LLMSelfAdaptiveException('"Action Input" is not in an legal JSON format')


def load_data_line(cfg, response_format, session, state):
    response_format = input_covert_json(response_format['Action Input'])
    if 'line_number' not in response_format:
        raise LLMSelfAdaptiveException(f'Data format error, missing "line_number" field')
    if 'file_name' in response_format:
        response_format['filename'] = response_format['file_name']
        del response_format['file_name']
    if 'filename' not in response_format:
        raise LLMSelfAdaptiveException(f'Data format error, missing "filename" field')
    res = data_extraction(cfg, filename=response_format['filename'],
                          line_number=response_format['line_number'])
    res = json.loads(res)
    if 'Label' in res:
        state.y['Label'] = res['Label']
        del res['Label']
    return json.dumps(res)


def data_preprocessing(llm, cfg, response_format, session, state: LTMDataStructure):
    try:
        response_format = json.loads(response_format['Action Input'])
    except:
        raise LLMSelfAdaptiveException(
            f'"Action Input" is not in an legal JSON format, perhaps the data is incomplete.')
    if 'data' in response_format:
        response_format = response_format['data']
    elif len(response_format) == 1:
        response_format = next(iter(response_format.values()))
    x = json.dumps(preprocessing(llm[main_llm], cfg, response_format))
    state.x = x
    return x


def classifier(llm, cfg, response_format, session, state):
    response_format = input_covert_json(response_format['Action Input'])
    if 'model_name' not in response_format:
        raise LLMSelfAdaptiveException(f'Data format error, missing "model_name" field')
    if 'data' not in response_format:
        raise LLMSelfAdaptiveException(f'Data format error, missing "data" field')
    return classification(llm[main_llm], cfg, model_name=response_format['model_name'], data=response_format['data'],
                          state=state)


def memory_retrieve(llm, cfg, response_format, session, state):
    return long_term_memory_retrieval(llm[main_llm], cfg, response_format['Action Input'], state)


def knowledge_retrieve(llm, cfg, response_format, session, state):
    return knowledge_retrieval(llm[main_llm], cfg, response_format['Action Input'], False)


def aggregation(llm, cfg, response_format, session, state):
    return e_aggregation(llm[main_llm], cfg, response_format)
