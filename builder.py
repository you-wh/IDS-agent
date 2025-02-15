from functools import partial

from toolbox import data_extraction, preprocessing, \
    classification, knowledge_retrieval, \
    long_term_memory_retrieval, aggregation


class Builder:
    def __init__(self, llm):
        self.llm = llm

        self.methods = {
            'data_extraction': partial(data_extraction, self.llm),
            'preprocessing': partial(preprocessing, self.llm),
            'classification': partial(classification, self.llm),
            'knowledge_retrieval': partial(knowledge_retrieval, self.llm),
            'long_term_memory_retrieval': partial(long_term_memory_retrieval, self.llm),
            'aggregation': partial(aggregation, self.llm)
        }

    def execute(self, method_name, *args, **kwargs):
        return self.methods[method_name](*args, **kwargs)
