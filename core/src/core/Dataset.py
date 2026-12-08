"""Dataset Handling unit
Handles dataset with pandas, sklearn internals for building simple interfaces for,
preprocessing unit and other modules to interact with dataset.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


class DataHandle:
    """
    Core Data Object

    + fetch meta information about dataset
    + builds feature indexing -> pipeline anchor
    + Helps with data cleaning 🛞
    """

    def __init__(self, path: str, target: str) -> None:
        # Internal data frame reference to handle
        self.df: pd.DataFrame
        self.path: str
        self.meta_info: dict[str, list]

        # path check
        if not (Path(path).is_file()):
            raise InvalidFileName("File does not exist")
        self.path = path  # path initiated

        self.meta_info = self.get_meta()

        # train test split module with feature indexing
        df = pd.read_csv(path)
        y = df[target] # fetch target
        X = df.drop(columns=[target])

        self.X_train, self.y_train, self.X_test, self.y_test = train_test_split(X,y, test_size=0.2, random_state=2)

    def get_meta(self):
        """Extracts meta information about dataset
        column indexing through categorical, numerical and id based
        for internal indexing routine"""
        df = pd.read_csv(self.path)
        columns = list(df.columns)

        categoricals = []
        numericals = []
        identifiers = []

        for col in columns:
            if df[col].dtype in ["int64", "float64"]:
                numericals.append(col)  # numerical
                continue
            if df[col].is_unique:
                # through numerical filter catches numbers :)
                identifiers.append(col)
                continue
            categoricals.append(col)  # WARNING: weak statement 🔖

        meta_information = {
            "categoricals": categoricals,
            "numericals": numericals,
            "identifiers": identifiers,
        }

        return meta_information  # meta information


class InvalidFileName(Exception):
    def __init__(self, message):
        self.message = message
        super().__init__(self.message)
