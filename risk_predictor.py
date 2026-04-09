import numpy as np 
from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor 
import pickle 
feature_cols = pickle.load(open("features.pkl", "rb")) # Load models 
diabetes_model = TabNetClassifier() 
diabetes_model.load_model("models/diabetes_model.zip") 
heart_model = TabNetClassifier() 
heart_model.load_model("models/heart_model.zip") 
hypertension_model = TabNetClassifier() 
hypertension_model.load_model("models/hypertension_model.zip") 
cardio_model = TabNetRegressor() 
cardio_model.load_model("models/cardio_model.zip") 
cancer_model = TabNetRegressor() 
cancer_model.load_model("models/cancer_model.zip")
def predict_risk(input_data):

    ordered_input = [input_data[col] for col in feature_cols]

    input_array = np.array([ordered_input], dtype=np.float32)

    diabetes = diabetes_model.predict_proba(input_array)[0][1] * 100
    heart = heart_model.predict_proba(input_array)[0][1] * 100
    hypertension = hypertension_model.predict_proba(input_array)[0][1] * 100

    cardio = max(0, min(100, float(cardio_model.predict(input_array)[0][0])))
    cancer = max(0, min(100, float(cancer_model.predict(input_array)[0][0])))

    results = {
        "Diabetes": diabetes,
        "Heart Disease": heart,
        "Hypertension": hypertension,
        "Cardiovascular Disease": cardio,
        "Cancer": cancer
    }

    predicted_disease = max(results, key=results.get)

    return results, predicted_disease