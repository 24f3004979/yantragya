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


class Data:
    '''
    Needs refactoration through separate units handling different part of the process
    a separate feature manager required for wiring up the features management,
    which would be finally used into the main load
    Fundamental data unit
    + Extracts meta information
    + Data report generator
        - Null reporting
        - duplicate report
    visualization unit would be handeled into separate section

    If if would also handle feature and target separatin it would be good :)
    With edit api new object needs to be returned at success
    '''
    def __init__(self, path=None, target=None, dataframe=None):
        '''Initiating data set object
        Either initiating from the external file via pandas csv
        initiating from existing data frame'''
        # Either initiation from path or direct initiation
        self.path = None
        self.df = None

        if path != None:
            self.path = path # initiation route from file path
            self.df = self.get_df()
        else:
            self.df = dataframe # direct initiation

        # initiate dtype
        self.dtype_info = {}
        numericals, categoricals = self.fetch_dtype()

        information = {
            'numericals' : numericals,
            'categoricals' : categoricals
        }
        self.dtype_info = information  # dtype initiation
        self.indexing = self.index_columns()  # could be used for indexing anchor

    # Fetch main data frame
    def get_df(self): # working

        if not(self.path):
            return self.df # simply existing return

        try:
            df = pd.read_csv(self.path)
            return df
        except FileNotFoundError as e:
            raise WrongPath

    def null_report(self, rank=5):  # working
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

    def index_columns(self):
        '''Builds internal indexing of the columns,
        for user references and fast look up through pandas
        Indexing columns would be used for anchroing the pipeline transformation
        '''
        columns = list(self.df.columns)

        i = 0
        indexing = {}
        for col in columns:
            indexing[col] = i
            i += 1
        return indexing

    def fetch_dtype(self):  # working
        '''returns the dtype information of the datset,
        for internal computation requirements  and user references

        required direction for the imputation units
        '''
        numericals = []
        categoricals = []

        # categorization logic is loose

        for col in self.df.columns:
            if self.df[col].dtype in (['int64', 'float64']):
                numericals.append(col)
            else:
                categoricals.append(col)

        return numericals, categoricals


    def fetch_dublicates(self):
        '''Simple fetch from main df about dublicated sum'''
        return self.df.duplicated().sum()

class WrongPath(Exception):
    '''Wrong path pased for initiating data object'''
    def __init__(self):
        pass
