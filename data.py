import pandas as pd 
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
csv_path = BASE_DIR / "data" / "student-mat.csv"

def load_data():
    return pd.read_csv(csv_path,sep=";")






