from .Dataset import *
from .Preprocessing import *

import pandas as pd

def main() -> None:
    d = DataHandle(path='/home/madhav/Data_preprocessing_V2.csv', target='Salary')
    bp = {
        'transformation' : {
            'minmax' : ['Age', 'Experience', 'EducationYears']
        },
        'pipeline' : {
            'HoursPerWeek' : ['minmax']
        }
    }
    pipe = build_pipe(bp)
    X_processed = pipe.fit_transform(d.X_train)
