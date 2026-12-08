# PREPROCESSING UNIT
"""
Build moduler usable pipeline for dataset,
information
+ feature index
+ blueprint based [ first version ]
+ moduler pipeline integration for the given dataset
"""

from scipy.spatial import transform
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, TargetEncoder

PROCESSING_UNITS = {
    'minmax' : MinMaxScaler,
    'onhot' : OneHotEncoder,
    'target' : TargetEncoder,
    'simple' : SimpleImputer
}

def _get_unit(unit_name:str):
    '''Spins up new class for each request'''
    return PROCESSING_UNITS[unit_name]()

'''
Crafting pipeline

Transformer build
    - individual transformer with targeted features bind
    - wraped into meta transformer with pass through

Pipeline build
    - Building individual pipeline for each feature
    with transformer wrapper to set targets

Combining both unit with feature union wrapper
'''

def transformer_build(transformer_bp):
    pipe = []
    operations = list(transformer_bp.keys())
    i = 0
    for operation in operations:
        element = (f'transf{i}', _get_unit(operation), transformer_bp[operation])
        i += 1
        pipe.append(element)

    final_pipe = ColumnTransformer(pipe, remainder='passthrough')
    return final_pipe # initiated instances for transformation pipeline

def pipeline_build(pipeline_bp):
    pipe = []
    features = list(pipeline_bp.keys())
    i = 0
    for feat in features:
        # build transformation steps
        sub_pipe = []
        for step in pipeline_bp[feat]:
            sub_pipe.append(_get_unit(step))
        element = (f'tr{i}', sub_pipe, feat)
        i += 1
        pipe.append(element)
    final_pipe = ColumnTransformer(pipe, remainder='passthrough')
    return final_pipe  # final pipeline build

def build_pipe(transformation_bp):
    transformation_unit = transformer_build(transformation_bp['transformation'])
    pipeline_unit = pipeline_build(transformation_bp['pipeline'])

    final_pipe = FeatureUnion([transformation_unit, pipeline_unit])
    return final_pipe # ultimate final pipeline build
