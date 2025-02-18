from scipy import spatial

from memory import LTMDataStructure


def compute_similarity(o1: LTMDataStructure, o2: LTMDataStructure, lambda_1=0.5, lambda_2=0.5):
    assert isinstance(o1, LTMDataStructure)
    assert isinstance(o2, LTMDataStructure)

    def r(o1_1, o2_2):
        return 1

    return lambda_1 * r(o1.t, o2.t) + lambda_2 * \
        (1 - spatial.distance.cosine(o1.tokenizer(o1.O), o2.tokenizer(o2.O)))


def long_term_memory_retrieval(llm, cfg, data):
    pass
