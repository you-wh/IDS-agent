import csv
import heapq
import os

import yaml


def properties_parser(properties):
    arguments = {}
    for key, item in properties.items():
        if item['type'] == 'ENVERSION':
            arguments[key] = os.environ[item['content']]
        elif item['type'] == 'TEXT':
            arguments[key] = item['content']
    return arguments


def build_arguments(histories, prompt, prompt_relation):
    arguments = {}
    for argument in prompt['properties']:
        arguments[argument] = histories[prompt_relation[argument]]
    return arguments


def count_csv_n_rows(filename):
    with open(filename, newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        row_count = sum(1 for _ in reader)
    return row_count


def read_yaml(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, 'r') as f:
        res = yaml.load(f, Loader=yaml.Loader)
    return res


def get_system_prompt(cfg):
    prompt_description = cfg['prompts-description']
    return prompt_description['system'], prompt_description['prompt']


class LLMSelfAdaptiveException(Exception):
    def __init__(self, msg):
        self.msg = msg

    def __str__(self):
        return self.msg


class KMaxWindow:
    def __init__(self, k):
        self.k = k
        self.heap = []

        self.max = None

    def top(self):
        return self.max

    def add(self, value):
        if len(self.heap) < self.k:
            heapq.heappush(self.heap, value)
        else:
            if value > self.heap[0]:
                heapq.heapreplace(self.heap, value)

        if self.max is None or self.max < value:
            self.max = value

    def get_max_k(self):
        return sorted(self.heap, reverse=True)
