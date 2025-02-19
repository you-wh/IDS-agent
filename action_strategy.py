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
        raise LLMSelfAdaptiveException('"Action Input" is in an illegal JSON format')


def load_data_line(cfg, response_format, session, state):
    response_format = input_covert_json(response_format['Action Input'])
    if 'line_number' not in response_format:
        raise LLMSelfAdaptiveException(f'Data format error, missing "line_number" field')
    if 'filename' not in response_format:
        raise LLMSelfAdaptiveException(f'Data format error, missing "filename" field')
    res = data_extraction(cfg, filename=response_format['filename'],
                          line_number=response_format['line_number'])
    state.y = res['label']
    del res['label']
    return res


def data_preprocessing(llm, cfg, response_format, session, state: LTMDataStructure):
    x = preprocessing(llm[main_llm], cfg, response_format['Action Input'])
    state.x = x
    return x


def classifier(llm, cfg, response_format, session, state):
    response_format = input_covert_json(response_format['Action Input'])
    if 'model_name' not in response_format:
        raise LLMSelfAdaptiveException(f'Data format error, missing "cmodel_name" field')
    if 'data' not in response_format:
        raise LLMSelfAdaptiveException(f'Data format error, missing "data" field')
    return classification(llm[main_llm], cfg, model_name=response_format['model_name'], data=response_format['data'])


def memory_retrieve(llm, cfg, response_format, session, state):
    return long_term_memory_retrieval(llm[main_llm], cfg, response_format['Action Input'], state)


def knowledge_retrieve(llm, cfg, response_format, session, state):
    return knowledge_retrieval(llm[main_llm], cfg, response_format['Action Input'])


def aggregation(llm, cfg, response_format, session, state):
    return e_aggregation(llm[main_llm], cfg, response_format)
