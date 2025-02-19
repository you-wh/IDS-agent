from functools import partial

from toolbox import data_extraction, preprocessing, \
    classification, knowledge_retrieval, \
    long_term_memory_retrieval, aggregation


class Builder:
    def __init__(self, llm, cfg):
        self.llm = llm
        self.cfg = cfg

        _action_2_llm = {
            'data_extraction': 'openai',
            'preprocessing': 'openai',
            'classification': 'openai',
            'knowledge_retrieval': 'openai',
            'long_term_memory_retrieval': 'openai',
            'aggregation': 'openai'
        }

        self.methods = {
            'data_extraction': partial(data_extraction, self.cfg),
            'preprocessing': partial(preprocessing,
                                     self.llm[_action_2_llm['preprocessing']], self.cfg),
            'classification': partial(classification,
                                      self.llm[_action_2_llm['classification']], self.cfg),
            'knowledge_retrieval': partial(knowledge_retrieval,
                                           self.llm[_action_2_llm['knowledge_retrieval']],
                                           self.cfg),
            'long_term_memory_retrieval': partial(long_term_memory_retrieval,
                                                  self.llm[_action_2_llm['long_term_memory_retrieval']],
                                                  self.cfg),
            'aggregation': partial(aggregation,
                                   self.llm[_action_2_llm['aggregation']],
                                   self.cfg)
        }

    def execute(self, method_name, *args, **kwargs):
        return self.methods[method_name](*args, **kwargs)
