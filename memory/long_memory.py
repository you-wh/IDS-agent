import os.path
import pickle
from abc import abstractmethod
from dataclasses import dataclass, field

import chromadb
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
        return self.client.embeddings.create(
            input=text,
            model=self.model
        ).data[0].embedding

    def __init__(self, api_key, model="text-embedding-3-small", base_url=None):
        if base_url is None:
            self.client = OpenAI(
                api_key=api_key
            )
        else:
            self.client = OpenAI(
                api_key=api_key,
                base_url=base_url
            )
        self.model = model


class ExternalSupportiveDocument:
    def __init__(self, path, tokenizer: Tokenizer):
        self.client = chromadb.PersistentClient(path=path)
        self.tokenizer = lambda text: tokenizer.tokenize(text)

    def get_collection(self):
        return self.client.get_or_create_collection(name='document', embedding_function=self.tokenizer)

    def query(self, query_embeddings, n_results=1, where=None, where_document=None):
        collection = self.get_collection()
        return collection.query(
            query_embeddings=query_embeddings,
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
    y: str

    tokenizer: Tokenizer = field(default=None, repr=False)

    def __getstate__(self):
        state = self.__dict__.copy()
        del state['tokenizer']
        return state

    def test_print(self):
        print('test.........')
        print(self.tokenizer)

    def set_tokenizer(self, tokenizer):
        self.tokenizer = tokenizer

    def compute_similarity(self, o, lambda_1=0.5, lambda_2=0.5):
        assert isinstance(o, LTMDataStructure)

        def r(o1, o2):
            return 0

        return lambda_1 * r(self.t, o.t) + lambda_2 * \
            (1 - spatial.distance.cosine(self.tokenizer(self.O), o.tokenizer(o.O)))


class LTM:
    @dataclass(frozen=True)
    class __ToyClass:
        similarity: int | float
        filename: str

        def __lt__(self, other):
            return self.similarity < other.similarity

        def __le__(self, other):
            return self.similarity <= other.similarity

        def __eq__(self, other):
            return self.similarity == other.similarity and self.filename == other.filename

        def __ne__(self, other):
            return self.similarity != other.similarity or self.filename != other.filename

        def __gt__(self, other):
            return self.similarity > other.similarity

        def __ge__(self, other):
            return self.similarity >= other.similarity

    def __init__(self, root):
        if not os.path.exists(root):
            os.makedirs(root)

        self.root = root

    def listdir(self):
        return os.listdir(self.root)

    def query(self, operator: LTMDataStructure, top_k=5):
        k_max_values = KMaxWindow(top_k)
        for filename in self.listdir():
            other = self.load_data(filename)
            similarity = operator.compute_similarity(other)

            k_max_values.add(LTM.__ToyClass(similarity, filename))
        return k_max_values.get_max_k()

    def save_data(self, data: LTMDataStructure):
        with open(os.path.join(self.root, f'{data.t}.pkl'), 'wb') as f:
            try:
                pickle.dump(data, f)
                return True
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
