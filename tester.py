import joblib
import numpy as np
import pandas as pd

model = joblib.load("model.pkl")

def predict_object(height, temp, threshold=0.55):

    if height > 3:
        height = height / 100


    sample = pd.DataFrame({"height": [height], "temp": [temp]})

    probs = model.predict_proba(sample)[0]
    labels = model.classes_


    max_prob_index = np.argmax(probs)
    max_prob = probs[max_prob_index]
    prediction = labels[max_prob_index]


    if max_prob < threshold:
        return "unknown", max_prob

    return prediction, max_prob


if __name__ == "__main__":
    print(predict_object(1.7, 36.5))
    print(predict_object(0.3, 38.7))
    print(predict_object(1.8, 41))
