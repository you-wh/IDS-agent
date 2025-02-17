from abc import abstractmethod

from openai import OpenAI

from .short_memory import Session


class Tokenizer:
    @abstractmethod
    def tokenize(self, text):
        raise NotImplementedError('Tokenizer not implemented')


class SBERTTokenizer(Tokenizer):
    def tokenize(self, text):
        pass


class OpenaiTokenizer(Tokenizer):
    def tokenize(self, text, model="text-embedding-3-small"):
        return self.client.embeddings.create(
            input=text,
            model=model
        ).data[0].embedding

    def __init__(self, api_key, base_url=None):
        if base_url is None:
            self.client = OpenAI(
                api_key=api_key
            )
        else:
            self.client = OpenAI(
                api_key=api_key,
                base_url=base_url
            )


class LongMemory:
    def save_session(self, session: Session):
        pass

    def get_all_sessions(self):
        pass

    def get_all_external_knowledge(self):
        pass
