from memory import LTMDataStructure
from toolbox import data_extraction, preprocessing, classification, long_term_memory_retrieval, knowledge_retrieval, \
    aggregation as e_aggregation


def load_data_line(cfg, response_format, session, state):
    if 'line_number' not in response_format:
        raise Exception(f'Data format error, missing "line_number" field')
    if 'filename' not in response_format:
        raise Exception(f'Data format error, missing "filename" field')
    data_extraction(cfg, filename=response_format['filename'],
                    line_number=response_format['line_number'])


def data_preprocessing(llm, cfg, response_format, session, state: LTMDataStructure):
    x = preprocessing(llm['openai'], cfg, response_format)
    state.x = x
    return x


def classifier(llm, cfg, response_format, session, state):
    if 'model_name' not in response_format:
        raise Exception(f'Data format error, missing "cmodel_name" field')
    if 'data' not in response_format:
        raise Exception(f'Data format error, missing "data" field')
    return classification(llm['openai'], cfg, model_name=response_format['model_name'], data=response_format['data'])


def memory_retrieve(llm, cfg, response_format, session, state):
    return long_term_memory_retrieval(llm['openai'], cfg, response_format, state)


def knowledge_retrieve(llm, cfg, response_format, session, state):
    return knowledge_retrieval(llm['openai'], cfg, response_format)


def aggregation(llm, cfg, response_format, session, state):
    return e_aggregation(llm['openai'], cfg, response_format)
