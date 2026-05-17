import sys
import os

# Add project root to Python path
sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            '..'
        )
    )
)

from app.prediction import predict_category


def test_prediction():

    sample_resume = (
        "Python SQL Machine Learning "
        "Data Analysis Pandas"
    )

    result = predict_category(sample_resume)

    assert result is not None