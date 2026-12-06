from .ingestion import *

data = Data(
    path='/home/madhav/Data_preprocessing_V2.csv'
)

def test_nullreport():
    report = data.null_report()
    print(report)

    assert type(report) == 'dict'