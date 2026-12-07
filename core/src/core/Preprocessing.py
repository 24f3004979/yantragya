# PREPROCESSING
'''Simple workflow for preprocessing unit, 
Defining simple workflow for defining nulls and building simple imputation pipeline, 
with sklearns existing workflow, and simplified with automated data type detection
and auto imputation pipeline setup.

CONVERTING DATASET INTO NUMBERS
'''
from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    MinMaxScaler,
    Normalizer,
    TargetEncoder,
    OneHotEncoder
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# Imputation and preprocessing units index
'''Units would fail if wrong dtype is targeted during initiation'''

imputation_units = {
    'most_frequent' : SimpleImputer(strategy='most_frequent'),
    'median' : SimpleImputer(strategy='median')
}

preprocessing = {
    'onehot' : OneHotEncoder(),
    'targeted' : TargetEncoder(),
    'minmax' : MinMaxScaler(),
    'norm' : Normalizer()
}

sources = {
    'imputation' : imputation_units,
    'preprocessing' : preprocessing
}

bundels = [imputation_units, preprocessing]
global_indexing = [elem for element in bundels for elem in element] # working

print('Internal global indexing :',global_indexing)

class Preprocessing:
    '''
    Constructs and initiates pipeline
    with defined blueprint based on internal code
    and returns the final preprocessing unit
    for model training

    Need fix with internal feature tracking logic
    '''
    def __init__(self, blueprint):
        
        self.blue_print = blueprint

    def build_pipe(self, blueprint, index_source):
        '''A simple element for building pipeline'''

        operations = list(blueprint.keys())
        target_source = sources[index_source]

        pipe = []

        for operation in operations:
            if not(operation in target_source):
                raise PipeLineBuildFailed('Pipe Build failed')

            targeted_columns = blueprint[operation] # list of targets
            unit = target_source[operation]

            # INFO: Explicit build for transformation units pipeline would fail
            elem = (operation, unit, targeted_columns)
            pipe.append(elem)

        return pipe

    def build_imputation_pipe(self, imputation_blueprint):
        '''Imputation blueprint builds the imputation pipeline'''
        pipe = self.build_pipe(imputation_blueprint, 'imputation')
        return pipe

    def build_preprocessing_pipe(self, preprocessing_blueprint):
        pipe = self.build_pipe(preprocessing_blueprint, 'preprocessing')
        return pipe

    def fetch_pipe(self):  # indexing bug persists 😖
        '''returns final build of the assembeled pipeline for imputation and preprocessing'''
        impute_bp = self.blue_print['imputation']
        pre_bp = self.blue_print['preprocessing']

        # Build transformers
        impute_tr = ColumnTransformer(self.build_imputation_pipe(impute_bp))
        pre_tr = ColumnTransformer(self.build_preprocessing_pipe(pre_bp))

        pipe = Pipeline(
            [
                ('imputation', impute_tr),
                ('preprocess', pre_tr)
            ]
        )
        return pipe

        
class PipeLineBuildFailed(Exception):
    '''Wrong arguments passed for building pipeline'''
    def __init__(self, message):
        self.message = message
        super().__init__(self.message)