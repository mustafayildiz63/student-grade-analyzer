import pytest
from data import  load_data

def test_load_data():
    data = load_data()
    required_columns = ["G1", "studytime", "failures", "G3"]

    assert data.shape == (395, 33)
    assert set(required_columns).issubset(data.columns)
    assert data[required_columns].notna().all().all()
    assert data["G3"].between(0, 20).all()
