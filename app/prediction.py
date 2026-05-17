import joblib


model = joblib.load('models/resume_classifier.pkl')


def predict_category(resume_text):

    prediction = model.predict([resume_text])

    return prediction[0]