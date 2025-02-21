import re
import time

import gym
import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel

from llms import SystemMessage, LLMsBase
from memory import Session, ExternalSupportiveDocument, build_tokenizer
from utils import get_system_prompt


class WikiInputFormat(BaseModel):
    thought: str
    action: str


# import wikipedia

def clean_str(p):
    return p.encode().decode("unicode-escape").encode("latin1").decode("utf-8")


class TextSpace(gym.spaces.Space):
    def contains(self, x) -> bool:
        """Return boolean specifying if x is a valid member of this space."""
        return isinstance(x, str)


class WikiEnv(gym.Env):
    def __init__(self):
        """
          Initialize the environment.
        """
        super().__init__()
        self.page = None  # current Wikipedia page
        self.obs = None  # current observation
        self.lookup_keyword = None  # current lookup keyword
        self.lookup_list = None  # list of paragraphs containing current lookup keyword
        self.lookup_cnt = None  # current lookup index
        self.steps = 0  # current number of steps
        self.answer = None  # current answer from the agent
        self.observation_space = self.action_space = TextSpace()
        self.search_time = 0
        self.num_searches = 0

    def _get_obs(self):
        return self.obs

    def _get_info(self):
        return {"steps": self.steps, "answer": self.answer}

    def reset(self, seed=None, return_info=False, options=None):
        # We need the following line to seed self.np_random
        # super().reset(seed=seed)
        self.obs = ("Interact with Wikipedia using search[], lookup[], and "
                    "finish[].\n")
        self.page = None
        self.lookup_keyword = None
        self.lookup_list = None
        self.lookup_cnt = None
        self.steps = 0
        self.answer = None
        observation = self._get_obs()
        info = self._get_info()
        return (observation, info) if return_info else observation

    def construct_lookup_list(self, keyword):
        # find all paragraphs
        if self.page is None:
            return []
        paragraphs = self.page.split("\n")
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        # find all sentence
        sentences = []
        for p in paragraphs:
            sentences += p.split('. ')
        sentences = [s.strip() + '.' for s in sentences if s.strip()]

        parts = sentences
        parts = [p for p in parts if keyword.lower() in p.lower()]
        return parts

    @staticmethod
    def get_page_obs(page):
        # find all paragraphs
        paragraphs = page.split("\n")
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        # find all sentence
        sentences = []
        for p in paragraphs:
            sentences += p.split('. ')
        sentences = [s.strip() + '.' for s in sentences if s.strip()]
        return ' '.join(sentences[:5])

        # ps = page.split("\n")
        # ret = ps[0]
        # for i in range(1, len(ps)):
        #   if len((ret + ps[i]).split(" ")) <= 50:
        #     ret += ps[i]
        #   else:
        #     break
        # return ret

    def search_step(self, entity):
        entity_ = entity.replace(" ", "+")
        search_url = f"https://en.wikipedia.org/w/index.php?search={entity_}"
        old_time = time.time()
        response_text = requests.get(search_url).text
        self.search_time += time.time() - old_time
        self.num_searches += 1
        soup = BeautifulSoup(response_text, features="html.parser")
        result_divs = soup.find_all("div", {"class": "mw-search-result-heading"})
        if result_divs:  # mismatch
            self.result_titles = [clean_str(div.get_text().strip()) for div in result_divs]
            self.obs = f"Could not find {entity}. Similar: {self.result_titles[:5]}."
        else:
            page = [p.get_text().strip() for p in soup.find_all("p") + soup.find_all("ul")]
            if any("may refer to:" in p for p in page):
                self.search_step("[" + entity + "]")
            else:
                self.page = ""
                for p in page:
                    if len(p.split(" ")) > 2:
                        self.page += clean_str(p)
                        if not p.endswith("\n"):
                            self.page += "\n"
                self.obs = self.get_page_obs(self.page)
                self.lookup_keyword = self.lookup_list = self.lookup_cnt = None

    def step(self, action):
        reward = 0
        done = False
        action = action.strip()
        if self.answer is not None:  # already finished
            done = True
            return self.obs, reward, done, self._get_info()

        pattern = re.compile('([a-zA-Z]+):? ?((?:.|\n)*)')
        match = pattern.match(action)
        re_action = match.group(1).strip().lower()
        entity = match.group(2).strip()
        if entity.startswith('[') and entity.endswith(']'):
            entity = entity[1:-1]

        if re_action == 'search':
            self.search_step(entity)
        elif re_action == 'lookup':
            keyword = entity
            if self.lookup_keyword != keyword:  # reset lookup
                self.lookup_keyword = keyword
                self.lookup_list = self.construct_lookup_list(keyword)
                self.lookup_cnt = 0
            if self.lookup_cnt >= len(self.lookup_list):
                self.obs = "No more results.\n"
            else:
                self.obs = f"(Result {self.lookup_cnt + 1} / {len(self.lookup_list)}) " + self.lookup_list[
                    self.lookup_cnt]
                self.lookup_cnt += 1
        elif re_action == 'finish':
            self.answer = entity
            done = True
            self.obs = f"Episode finished, reward = {reward}\n"
        elif re_action == 'think':
            self.obs = "Nice thought."
        else:
            self.obs = "Invalid action: {}".format(action)

        self.steps += 1

        return self.obs, reward, done, self._get_info()

    def get_time_info(self):
        speed = self.search_time / self.num_searches if self.num_searches else 0
        return {
            "call_speed": speed,
            "call_time": self.search_time,
            "num_calls": self.num_searches,
        }


def step(env, action):
    attempts = 0
    while attempts < 10:
        try:
            return env.step(action)
        except requests.exceptions.Timeout:
            attempts += 1


def wiki_think(llm: LLMsBase, cfg, question, to_print=True):
    env = WikiEnv()

    prompts = cfg['prompts-description']
    systems = prompts['system']

    wiki_systems = [SystemMessage('system', systems['wiki-system'])]
    session = Session(wiki_systems)

    done, r, info = None, None, None
    # -------------------
    if to_print:
        print(question)
    session.add_message(SystemMessage('user', question))

    n_calls, n_badcalls = 0, 0
    for i in range(1, 8):
        n_calls += 1
        completions = llm.answer(session.get_prompts())
        thought_action = llm.get_content(completions)
        try:
            span = re.search(r'[Aa]ction:? ?', thought_action).span()

            thought = thought_action[:span[0]].strip()
            action = thought_action[span[1]:].strip()
        except:
            print('ohh...', thought_action)
            n_badcalls += 1
            n_calls += 1
            thought = thought_action.strip()
            if thought.startswith('Finish:') or thought.startswith('finish:'):
                thought = thought[len('Finish:'):].strip()
            if not (thought.startswith('Finish: [') or thought.startswith('finish: [')):
                thought = f'finish: [{thought}]'
            action = thought

        obs, r, done, info = step(env, action[0].lower() + action[1:])
        obs = obs.replace('\\n', '')
        step_str = f"Thought {i}: {thought}\nAction {i}: {action}\nObservation {i}: {obs}\n"
        session.add_message(SystemMessage('assistant', llm.get_content(completions)))
        if done:
            session.add_message(SystemMessage('user', f'Observation: {obs}\n\nAnswer: {info["answer"]}'))
        else:
            session.add_message(SystemMessage('user', f'Observation: {obs}'))

        if to_print:
            print(step_str)
        if done:
            break
    if not done:
        obs, r, done, info = step(env, "finish[]")
    if to_print:
        print(info, '\n')
    # info.update({'n_calls': n_calls, 'n_badcalls': n_badcalls, 'traj': prompt})
    return r, info


def support_document_search(llm: LLMsBase, cfg, question):
    top_k = cfg['top-k']
    tokenizer = build_tokenizer(cfg['tokenizer'])
    esd = ExternalSupportiveDocument(cfg['external-knowledge-base'], tokenizer)

    systems, prompts = get_system_prompt(cfg)

    query = llm.answer([SystemMessage('system', systems['question-text']), SystemMessage('user', question)])
    text_embedding = tokenizer(llm.get_content(query))
    res = esd.query(query_embeddings=text_embedding, n_results=top_k)
    res = '\n\n'.join(list(f'<text>\n{item}\n</text>' for item in res['documents'][0]))

    summary_prompt = prompts['external-knowledge-summary']
    task_des = summary_prompt['content']
    if summary_prompt['if-format']:
        task_des = task_des.format(**{summary_prompt['properties'][0]: res})
    return llm.get_content(
        llm.answer([SystemMessage('system', systems['summary-system']),
                    SystemMessage('user', task_des)]))


def knowledge_retrieval(llm, cfg, query, to_print=True):
    _, info = wiki_think(llm, cfg, f'Query: {query}', to_print=to_print)
    external_knowledge = support_document_search(llm, cfg, query)

    gather_res = {
        'Wikipedia search': info['answer'],
        'External knowledge base retrieval': external_knowledge
    }
    res = []
    for key, item in gather_res.items():
        item = item.strip()
        if item == '':
            item = 'No answer found.'
        res.append(f'{key}:\n<text>\n{item}\n</text>')

    systems, prompts = get_system_prompt(cfg)

    sum_prompt = prompts['external-knowledge-summary']
    task_des = sum_prompt['content']
    if sum_prompt['if-format']:
        task_des = task_des.format(**{sum_prompt['properties'][0]: '\n\n'.join(res)})

    return llm.get_content(
        llm.answer([SystemMessage('system', systems['summary-system']),
                    SystemMessage('user', task_des)]))
