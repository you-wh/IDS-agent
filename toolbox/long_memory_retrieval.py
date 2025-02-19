import os

from memory import LTM


def long_term_memory_retrieval(llm, cfg, data, state):
    ltm = LTM(os.path.join(cfg['data-dir'], 'long_term_memory'))

    res = ltm.query(state, cfg['top-k'])
    k = len(res)
    res = "\n".join(list(f'Case {idx}: {item.x}\nResult: {item.y}' for idx, item in enumerate(res)))
    return f'We retrieved {k} examples from previous use cases, and the results are as follows:\n\n{res}'
