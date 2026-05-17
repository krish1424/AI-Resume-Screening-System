from app.prediction import predict_category


def test_prediction():

    sample_resume = "Python SQL Machine Learning Data Analysis"

    result = predict_category(sample_resume)

    assert result is not None