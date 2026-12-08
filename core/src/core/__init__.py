from .Dataset import *

import pandas as pd

def main() -> None:
    d = Dataset(path='/home/madhav/Data_preprocessing_V2.csv', target='Salary')
    print(d.indexes)