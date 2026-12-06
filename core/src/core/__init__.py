from .ingestion import Data

def main() -> None:
    data = Data(
        path='/home/madhav/Data_preprocessing_V2.csv'
    )
    print(data.null_report())
    print("Hello from core!")
