# INGESTION UNIT
'''
Data handling interface
1. Build comprehensive dataset report
2. Key highlight through dataset
3. type inspection logic
4. Null handle tools

Targeted aim through ingestion : 
Loading dataset, and building core required information report
'''
import pandas as pd
import matplotlib.pyplot as plt


class Data:
    '''
    Fundamental data unit
    + Extracts meta information
    + Data report generator
        - Null reporting
        - duplicate report
    visualization unit would be handeled into separate section
    '''
    def __init__(self, path:str):
        self.path = path
        self.df = self.get_df()

    # Fetch main data frame
    def get_df(self):
        try:
            df = pd.read_csv(self.path)
            return df
        except FileNotFoundError as e:
            raise WrongPath

    def null_report(self, rank=5):
        '''Returns null information with Bin
        Procedure
        1. rankers null values
        2. can extend the listing through bins
        3. Makes other bin
        returns the final report dictionary
        
        Strong convinient conversion from pandas to pythonic standard'''

        null_info = self.df.isnull().sum()
        indexing = null_info.sort_values(ascending=False).index

        rankers = indexing[:rank]
        other_sum = int(null_info[indexing[rank:]].sum())

        report = {}
        for ranker in rankers:
            report[ranker] = int(null_info[ranker])

        report['others'] = other_sum

        return report

    def fetch_dublicates(self):
        '''Simple fetch from main df about dublicated sum'''
        return self.df.duplicated().sum() 


class WrongPath(Exception):
    '''Wrong path pased for initiating data object'''
    def __init__(self):
        pass
