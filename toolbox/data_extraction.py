import os

import pandas as pd
from pydantic import BaseModel


class Arguments(BaseModel):
    filename: str
    line_number: int


class DataExtractionInputFormat(BaseModel):
    Thought: str
    Action: str
    Action_Input: Arguments


def data_extraction(cfg, filename, line_number):
    if cfg is not None and 'data-dir' in cfg:
        filename = os.path.join(cfg['data-dir'], filename)
    header = pd.read_csv(filename, nrows=0).columns.tolist()
    it = pd.read_csv(filename, skiprows=line_number, nrows=1, chunksize=1)
    for row in it:
        return pd.DataFrame([row.iloc[0].to_list()], columns=header).iloc[0].to_json()
