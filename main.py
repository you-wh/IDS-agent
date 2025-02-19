import os
import re
import time
from functools import partial

from dotenv import load_dotenv
from openai import BadRequestError

from action_strategy import load_data_line, data_preprocessing, classifier, memory_retrieve, knowledge_retrieve, \
    aggregation
from llms import build_llm
from memory import Session, LTMDataStructure, build_tokenizer
from parse import get_arguments, load_cfg
from toolbox import model_name_list
from utils import get_system_prompt, SystemMessage, LLMSelfAdaptiveException


def parse_thought(text: str):
    pattern = r'[Tt]hought: ?'
    match = re.match(pattern, text)
    if match is None:
        raise LLMSelfAdaptiveException('Invalid Thought')
    span = match.span()
    return text[span[1]:].strip()


def parse_action_input(text: str):
    pattern = r'[Aa]ction [Ii]nput: ?'
    match = re.match(pattern, text)
    if match is None:
        raise LLMSelfAdaptiveException('Invalid Action Input')
    span = match.span()
    return text[span[1]:].strip()


def parse_response(response: str):
    response = response.strip().replace('*', '')

    action_pattern = re.compile('\s+[Aa]ction: ?([a-zA-Z0-9_]*)\s+')
    match = action_pattern.search(response)
    if match is not None:
        span = match.span()
        thought = response[:span[0]].strip()
        action_input = response[span[1]:].strip()
        return {
            'Thought': parse_thought(thought),
            'Action': match.group(1),
            'Action Input': parse_action_input(action_input),
        }

    final_pattern = re.compile('\s+[Ff]inal [Aa]nswer:\s+')
    match = final_pattern.search(response)
    if match is not None:
        span = match.span()
        thought = response[:span[0]].strip()
        final_result = response[span[1]:].strip()
        return {
            'Thought': parse_thought(thought),
            'Final Result': final_result,
        }
    raise LLMSelfAdaptiveException(
        'Incorrect response format. '
        'The possible reason is the necessary line breaks between "Thought," "Action," or "Final Answer. '
        'Please output strictly in the format indicated.')


def ids(cfg, llm, tokenizer, action_adapter):
    filename = cfg['dataset']
    # n_row = count_csv_n_rows(os.path.join(cfg['data-dir'], filename))
    n_row = 124  # testing
    systems, prompts = get_system_prompt(cfg)
    system, prompt = (SystemMessage('system',
                                    systems['IDS-General'].format(optional_models=','.join(model_name_list))),
                      prompts['user-input'])
    session = Session([system])

    llm = llm['xiaoai']

    for idx in range(n_row):
        session.clear_history()
        state = LTMDataStructure(time.time(), '', [], [], [], '', tokenizer)
        user_input = prompt['content'].format(file_name=filename, line_number=idx + 1)
        session.add_message(SystemMessage('user', user_input))

        while True:
            try:
                completion = llm.answer(session.get_prompts())

                response = llm.get_content(completion)
                try:
                    response_format = parse_response(response)
                    if 'Final Result' in response_format:
                        state.y = response_format['Final Result']
                        # TODO: Save result
                        break

                    observation = action_adapter[response_format['Action']](response_format, session, state)

                    state.R.append(response_format['Thought'])
                    state.A.append(response_format['Action'])
                    state.O.append(observation)
                    session.add_message(SystemMessage('assistant', response))
                    session.add_message(SystemMessage('user', f'Observation: {observation}'))
                except LLMSelfAdaptiveException as e:
                    print(e)

                    # handling llm self-adaptive exception
                    session.add_message(SystemMessage('assistant', response))
                    session.add_message(SystemMessage('user', str(e)))
                except Exception as e:
                    print(e)
                    exit(-1)
            except BadRequestError as e:
                print(e)

                time.sleep(0.1)


def build_task(cfg):
    llm = {}
    for key, item in cfg['llm'].items():
        arguments = {
            'llm_model': item['llm-model'],
            'api_key': os.environ[item['api-key']],
            'base_url': None,
            'base_option': None
        }
        if 'base-url' in item:
            arguments['base_url'] = os.environ[item['base-url']]
        if 'base-option' in item:
            arguments['base_option'] = item['base-option']
        llm[key] = build_llm(**arguments)
    # builder = Builder(llm, cfg)

    action_strategy = {
        'load_data_line': partial(load_data_line, cfg),
        'data_preprocessing': partial(data_preprocessing, llm, cfg),
        'classifier': partial(classifier, llm, cfg),
        'memory_retrieve': partial(memory_retrieve, llm, cfg),
        'knowledge_retrieve': partial(knowledge_retrieve, llm, cfg),
        'aggregation': partial(aggregation, llm, cfg),
    }

    return action_strategy, llm, build_tokenizer(cfg['tokenizer'])


if __name__ == '__main__':
    load_dotenv()

    args = get_arguments()
    cfg = load_cfg(args.config)
    cfg['dataset'] = args.dataset

    action_strategy, llm, tokenizer = build_task(cfg)
    ids(cfg, llm, tokenizer, action_strategy)
