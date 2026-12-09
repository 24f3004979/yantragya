# dataset
"""
Fundamental dataset object
+ Internal report generation
+ null reporting
+ internal dataset separation logic
"""

from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split

from .exceptions import WrongPathPassed
from .utils import cardinality_check


class Dataset:
    """
    Dataset : fundamental data object

    Handles basic first order traversal for meta information
    for downstream operation in further following modules.

    + Meta dictionary about data types information
    + Null reports
    + Duplicate information
    + train test spliting
    """

    def __init__(self, path: str, target: str) -> None:
        self.path: str
        self.meta_information: dict[str, list[str]]

        if not (Path(path).is_file()):
            raise WrongPathPassed("Dataset initiation terminated")

        # Internal variable declaration
        self.path = path
        self.target = target
        # META INFORMATION CAN HELP INTO BUILDING THE PIPELINE FOR THE COLUMNS
        self.meta_information = self.__fetch_information()

    def __fetch_information(self) -> dict[str, list[str]]:  # working
        """
        Builds internal data structure for the meta information about dataset
        which could be used for building pipeline, internal indexing and meta inspection

        checks identifier information through pearson cofficient check
        with simple pandas dtype check builds the meta_information dictionary

        meta_information = {
            'categorical' : categorical features,
            'numerical' : numerical features,
            'target' : target feature name,
        }
        """
        categoricals = []
        numericals = []
        identifier = []

        df = pd.read_csv(self.path)
        columns = list(df.columns)
        # targeted column from the core dataset
        target_column = df[self.target]

        # NAIVE APPROACH FOR DATA TYPE SEPARATION
        for col in columns:
            dtype = df[col].dtype
            feature_column = df[col]

            if dtype == "int64":
                # Check if cardinality is strictly 1.0
                card_check = cardinality_check(feature_column)
                # Pearson correlation check validation logic
                if card_check:
                    r, p_value = pearsonr(feature_column, target_column)
                    r, p_value = float(r), float(p_value)
                    if (p_value < 0.5) and (abs(r) > 0.3):
                        numericals.append(col)
                    else:
                        identifier.append(col)  # identifier element
                else:
                    pass
            elif dtype in ["int64", "float64"]:
                numericals.append(col)
            elif dtype == "str":
                # CARDINALITY CHECK REQUIRED BEFORE GOING INTO CATEGORICAL DATASET
                card_check = cardinality_check(feature_column)
                if card_check:
                    identifier.append(col)
                    continue  # next iteration
                categoricals.append(col)

        return {
            "categorical": categoricals,
            "numerical": numericals,
            "identifier": identifier,
        }

    def data_setup(self, split_size=0.2, random_state=0):
        """Makes simple dataset setup
        Makes split and returns the split output

        Making target referening with the internal target variable
        """
        df = pd.read_csv(self.path)
        y = df[self.target]
        X = df.drop(columns=[self.target])

        return train_test_split(X, y, random_state=random_state, test_size=split_size)
