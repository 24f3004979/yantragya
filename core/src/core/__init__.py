from .ingestion import Data
from .Preprocessing import *

import pandas as pd

def main() -> None:
    
    impute = {
        'median' : [1]
    }
    pre = {
        'targeted' : [1]
    }

    bp = {
        'imputation' : impute,
        'preprocessing' : pre
    }

    # Initiating feature matrix
    df = pd.read_csv('/home/madhav/Data_preprocessing_V2.csv')
    y = df['Salary']

    X = df.drop(
        columns=['Salary']
    )

    # targeting experience 
    data = Data(dataframe=X)

    p = Preprocessing(bp)
    pipe = p.fetch_pipe()

    X_processed = pipe.fit_transform(X, y)

    
