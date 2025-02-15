from pydantic import BaseModel


class Arguments(BaseModel):
    filename: str
    line_number: int


class DataExtractionInputFormat(BaseModel):
    Thought: str
    Action: str
    Action_Input: Arguments


def data_extraction(filename, line_number):
    pass
