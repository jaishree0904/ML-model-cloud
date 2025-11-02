from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_get_root():
    """Test the root endpoint"""
    r = client.get("/")
    assert r.status_code == 200
    assert r.json() == {"message": "Welcome to the Census Income Prediction API!"}

def test_post_predict_under_50k():
    """Test prediction for income <=50K"""
    sample = {
        "age": 39,
        "workclass": "State-gov",
        "fnlgt": 77516,
        "education": "Bachelors",
        "education_num": 13,
        "marital_status": "Never-married",
        "occupation": "Adm-clerical",
        "relationship": "Not-in-family",
        "race": "White",
        "sex": "Male",
        "capital_gain": 2174,
        "capital_loss": 0,
        "hours_per_week": 40,
        "native_country": "United-States"
    }
    r = client.post("/predict/", json=sample)
    assert r.status_code == 200
    assert "prediction" in r.json()

def test_post_predict_over_50k():
    """Test prediction for income >50K"""
    sample = {
        "age": 52,
        "workclass": "Self-emp-not-inc",
        "fnlgt": 209642,
        "education": "HS-grad",
        "education_num": 9,
        "marital_status": "Married-civ-spouse",
        "occupation": "Exec-managerial",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "capital_gain": 99999,
        "capital_loss": 0,
        "hours_per_week": 60,
        "native_country": "United-States"
    }
    r = client.post("/predict/", json=sample)
    assert r.status_code == 200
    assert "prediction" in r.json()
