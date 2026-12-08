#  DATASET 
'''
Fundamental element for the program, for handling dataset,
internal logic for making train test split based on config,
seting up simple internal indexing for features,

Automatic preprocessing pipeline build based on data type inferences, 
or following user guided blueprint at initiating sequence
'''
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

class Dataset:
    def __init__(self, path=None, target=None, theshold=0.80, split_ratio=0.2, state_num=2):
        '''
        initiates datafrmae with pathway,
        require logic for dataframe based initiation

        1. Foundational preprocessing
            + Drops identification dataset
            + Extream low variant columns
        2. Data type criticals [ require more checks and layers for this layer ]
        3. Auto indexing of features for internal references after cleaning
        4. Maps the global indexing for references
        5. Generates basic dataset report via pandas api
        '''
        # Internal variables
        self.df = None
        self.target = target

        try:
            if path:
                df = pd.read_csv(path)
                self.df = df
            else:
                raise ValueError('Dataset initiation terminated')
        except ValueError as e:
            raise ValueError(f'Initiation terminated {e}')
        except FileNotFoundError as e:
            raise Exception("File does not exist")

        # Target validation
        columns = list(self.df.columns)
        total = len(self.df)

        if (not(target in columns)) and (target is not None):
            raise Exception('Wrong target provided')

        # REMOVING THROUGH SIMPLE VARIATION CHECK IS NOT VALID PROFF

        y = self.df[target]
        X = self.remove(
            [target], index_sync=False
        )

        # Initiating simple separation logic
        X_train, X_test, y_train, y_test = train_test_split(
            X,y, test_size=0.2, random_state=state_num
        )

        # index anchor
        '''Main reference for further processing,,
        into other units, taking slice from main frame with this
        anchored indexes of columns'''
        self.indexes = list(X_train.columns)
        # Initiating internal essential WARNING: could make things a bit more heavy
        self.X_train, self.y_train, self.X_test, self.y_test = X_train, y_train, X_test, y_test

        # clearning low variability dataset
        '''
        internal removal of targets containing really low variability, 
        either dominated with one single element

        or imbalance is really high which adds no value overall
        '''


    def remove(self, targets:list[str], index_sync=True):
        '''Would need to sync removing a column through internal feature indexing lookup
        Since the indexing would break the other pipelines if not taken care with
        
        Iterate targets
            check if target exist into internal indexing
            if exists
                remove from indexing
                change the rest of the elements from that index to one less
                for internal pipeline to work

        With index sync route
        internal indexes are edited, 
        which would help into loading the dataset for the preprocessing unit
        '''
        if index_sync:
            for target in targets:
                if target in self.indexes:
                    position = self.indexes.index(target)
                    del self.indexes[position]  # index anchor

            return self.indexes  # Final indexing through removal cycle

        # Working for removing from targeted df
        return self.df.drop(
            columns=targets
        )  # Main reference target