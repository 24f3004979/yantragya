# TRANSFORMATION
"""
Builds the transformation pipeline,
through given blueprint of the dataset,
iterates the elements and builds the final return of the pipeline state,

simple implementation of building pipeline internally
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    Normalizer,
    OneHotEncoder,
    StandardScaler,
    TargetEncoder,
)

from core.exceptions import WrongBluePrint

transformers = {
    "norm": Normalizer,
    "onehot": OneHotEncoder,
    "standard": StandardScaler,
    "target": TargetEncoder,
}


def get_operation(opr: str):
    if opr in list(transformers.keys()):
        return transformers[opr]()  # initiated class
    raise WrongBluePrint


def build_transformation(bp: dict[str, list[str]]):  # test required
    targeted_operations = list(bp.keys())  # targeted operation
    pipe = []  # final build listing

    for operation in targeted_operations:
        targets = bp[operation]
        elem = (f"transf{operation}", get_operation(operation), targets)
        pipe.append(elem)
    return ColumnTransformer(pipe)  # final column transformer object
