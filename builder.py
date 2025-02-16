from functools import partial

from toolbox import data_extraction, preprocessing, \
    classification, knowledge_retrieval, \
    long_term_memory_retrieval, aggregation


class Builder:
    def __init__(self, llm, cfg):
        self.llm = llm
        self.cfg = cfg

        self.methods = {
            'data_extraction': partial(data_extraction, self.cfg),
            'preprocessing': partial(preprocessing, self.llm, self.cfg),
            'classification': partial(classification, self.llm, self.cfg),
            'knowledge_retrieval': partial(knowledge_retrieval, self.llm, self.cfg),
            'long_term_memory_retrieval': partial(long_term_memory_retrieval, self.llm, self.cfg),
            'aggregation': partial(aggregation, self.llm, self.cfg)
        }

    def execute(self, method_name, *args, **kwargs):
        return self.methods[method_name](*args, **kwargs)
