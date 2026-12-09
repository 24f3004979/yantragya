from .dataset import Dataset


def main() -> None:
    path = "/home/madhav/workstation/Lab/experiment/data/csv/titatic-dataset.csv"
    d = Dataset(path, "weight")
    print(d.meta_information)
