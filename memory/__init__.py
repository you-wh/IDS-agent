from utils import properties_parser
from .long_memory import LTMDataStructure, OpenaiTokenizer, Tokenizer, ExternalSupportiveDocument, LTM
from .short_memory import Session, SessionManager

tokenizer_list = {
    'openai': OpenaiTokenizer
}


def build_tokenizer(cfg):
    tokenizer_name = cfg['name']
    properties = properties_parser(cfg['properties'])
    return tokenizer_list[tokenizer_name](**properties)


__all__ = ['Session', 'SessionManager', 'LTMDataStructure', 'OpenaiTokenizer', 'Tokenizer',
           'ExternalSupportiveDocument', 'build_tokenizer', 'LTM']
