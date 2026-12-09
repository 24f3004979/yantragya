from core.transformations import build_transformation

from .dataset import Dataset


def main() -> None:
    path = "/home/madhav/workstation/Lab/experiment/data/csv/flights.csv"
    d = Dataset(path, "Price")
    print(d.meta_information)
