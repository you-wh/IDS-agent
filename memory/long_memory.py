import os.path
import pickle
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import chromadb
from chromadb.utils.embedding_functions import EmbeddingFunction
from openai import OpenAI
from scipy import spatial

from utils import KMaxWindow


class Tokenizer:
    def __call__(self, text):
        return self.tokenize(text)

    @abstractmethod
    def tokenize(self, text):
        raise NotImplementedError('Tokenizer not implemented')


class SBERTTokenizer(Tokenizer):
    def tokenize(self, text):
        pass


class CoSENTTokenizer(Tokenizer):
    def tokenize(self, text):
        pass


class OpenaiTokenizer(Tokenizer):
    def tokenize(self, text):
        embeddings = self.client.embeddings.create(
            input=text,
            model=self.model
        )
        res = []
        for embed in embeddings.data:
            res.append(embed.embedding)
        return res

    def __init__(self, api_key, model="text-embedding-3-small", base_url=None):
        self.client = OpenAI(api_key=api_key) if base_url is None else OpenAI(api_key=api_key, base_url=base_url)

        self.model = model


class ExternalSupportiveDocument:
    def __init__(self, path, tokenizer: Optional[Tokenizer]):
        self.client = chromadb.PersistentClient(path=path)

        class EmbeddingsAdapter(EmbeddingFunction):
            def __call__(self, text):
                return tokenizer(text)

        self.tokenizer = EmbeddingsAdapter() if tokenizer is not None else None

    def get_collection(self):
        return self.client.get_or_create_collection(name='document', embedding_function=self.tokenizer)

    def query(self, *, query_embeddings=None, query_texts: Optional[list[str]] = None, n_results=1, where=None,
              where_document=None):
        collection = self.get_collection()
        return collection.query(
            query_embeddings=query_embeddings,
            query_texts=query_texts,
            n_results=n_results,
            where=where,
            where_document=where_document
        )

    def add(self, ids=None, embeddings=None, metadatas=None, documents=None):
        collection = self.get_collection()
        collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents
        )

    def get(self, ids=None, where=None, where_document=None):
        collection = self.get_collection()
        return collection.get(
            ids=ids,
            where=where,
            where_document=where_document
        )

    def update(self, ids, embeddings=None, metadatas=None, documents=None):
        collection = self.get_collection()
        collection.update(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents
        )

    def delete(self, ids=None, where=None, where_document=None):
        collection = self.get_collection()
        collection.delete(
            ids=ids,
            where=where,
            where_document=where_document
        )


@dataclass
class LTMDataStructure:
    t: int | float
    x: str
    R: list[str]
    A: list[str]
    O: list[str]
    y: dict
    final: str

    tokenizer: Tokenizer = field(default=None, repr=False)

    @staticmethod
    def r(t1, t2, t):
        return 1 - (t1 - t2) / (t1 - t)

    @staticmethod
    def shrink_d(data):
        res = []
        for d in data:
            res.extend(d)
        return res

    def __getstate__(self):
        state = self.__dict__.copy()
        del state['tokenizer']
        return state

    def test_print(self):
        print('test.........')
        print(self.tokenizer)

    def set_tokenizer(self, tokenizer):
        self.tokenizer = tokenizer

    def compute_similarity(self, o, t, lambda_1=0.5, lambda_2=0.5):
        assert isinstance(o, LTMDataStructure)
        m = len(self.O)

        embed1 = LTMDataStructure.shrink_d(self.tokenizer(self.O[:m]))
        embed2 = LTMDataStructure.shrink_d(o.tokenizer(o.O[:m]))

        return lambda_1 * LTMDataStructure.r(self.t, o.t, t) + lambda_2 * \
            (1 - spatial.distance.cosine(embed1, embed2))


class LTM:
    @dataclass(frozen=True)
    class _ToyClass:
        similarity: int | float
        file: LTMDataStructure

        def __lt__(self, other):
            return self.similarity < other.similarity

        def __le__(self, other):
            return self.similarity <= other.similarity

        def __eq__(self, other):
            return self.similarity == other.similarity and self.file.t == other.file.t

        def __ne__(self, other):
            return self.similarity != other.similarity or self.file.t != other.file.t

        def __gt__(self, other):
            return self.similarity > other.similarity

        def __ge__(self, other):
            return self.similarity >= other.similarity

    def __init__(self, root):
        if not os.path.exists(root):
            os.makedirs(root)

        self.root = root
        self.t = -1

        for filename in self.listdir():
            item = self.load_data(filename)
            if self.t == -1 or self.t > item.t:
                self.t = item.t

    def listdir(self):
        return os.listdir(self.root)

    def query(self, operator: LTMDataStructure, top_k=5):
        k_max_values = KMaxWindow(top_k)
        for filename in self.listdir():
            other = self.load_data(filename)
            similarity = operator.compute_similarity(other, self.t)

            k_max_values.add(LTM._ToyClass(similarity, other))
        return k_max_values.get_max_k()

    def save_data(self, data: LTMDataStructure):
        with open(os.path.join(self.root, f'{data.t}.pkl'), 'wb') as f:
            try:
                pickle.dump(data, f)
                if self.t == -1 or self.t > data.t:
                    self.t = data.t
                return f'{data.t}.pkl'
            except Exception as e:
                print(e)
                return False

    def load_data(self, file_name):
        with open(os.path.join(self.root, file_name), 'rb') as f:
            try:
                return pickle.load(f)
            except Exception as e:
                print(e)
                return None

    def delete_data(self, file_name):
        try:
            os.remove(os.path.join(self.root, file_name))
        except FileNotFoundError:
            print(f'File {file_name} not found')
