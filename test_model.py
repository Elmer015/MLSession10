import joblib
import pandas as pd
import pytest

from teen_mental_health_utils import FEATURE_COLUMNS, MODEL_PATH


@pytest.fixture(scope="session")
def model():
    if not MODEL_PATH.exists():
        pytest.fail(
            f"Model file not found at {MODEL_PATH}. Run train_model.py first."
        )
    return joblib.load(MODEL_PATH)


def make_sample_frame(**overrides):
    sample = {
        "age": 14,
        "gender": "male",
        "daily_social_media_hours": 7.9,
        "platform_usage": "Instagram",
        "sleep_hours": 7.4,
        "screen_time_before_sleep": 2.9,
        "academic_performance": 3.01,
        "physical_activity": 1.5,
        "social_interaction_level": "low",
        "stress_level": 2,
        "anxiety_level": 2,
        "addiction_level": 1,
    }
    sample.update(overrides)
    return pd.DataFrame([sample], columns=FEATURE_COLUMNS)


def test_model_loaded(model):
    assert model is not None


def test_prediction_shape(model):
    sample = make_sample_frame()
    prediction = model.predict(sample)
    assert len(prediction) == 1


def test_probability_sum(model):
    sample = make_sample_frame()
    probabilities = model.predict_proba(sample)[0]
    assert abs(probabilities.sum() - 1.0) < 1e-6


def test_known_prediction(model):
    sample = make_sample_frame()
    prediction = model.predict(sample)[0]
    assert prediction == 0


@pytest.mark.parametrize(
    "sample, expected",
    [
        (
            make_sample_frame(
                age=14,
                gender="male",
                daily_social_media_hours=7.9,
                platform_usage="Instagram",
                sleep_hours=7.4,
                screen_time_before_sleep=2.9,
                academic_performance=3.01,
                physical_activity=1.5,
                social_interaction_level="low",
                stress_level=2,
                anxiety_level=2,
                addiction_level=1,
            ),
            0,
        ),
        (
            make_sample_frame(
                age=18,
                gender="male",
                daily_social_media_hours=6.2,
                platform_usage="Instagram",
                sleep_hours=4.1,
                screen_time_before_sleep=2.8,
                academic_performance=3.41,
                physical_activity=1.1,
                social_interaction_level="medium",
                stress_level=7,
                anxiety_level=8,
                addiction_level=1,
            ),
            1,
        ),
        (make_sample_frame(age=19, gender="female", daily_social_media_hours=1.9, platform_usage="TikTok", sleep_hours=8.0, screen_time_before_sleep=2.9, academic_performance=3.22, physical_activity=0.8, social_interaction_level="high", stress_level=8, anxiety_level=1, addiction_level=10), 0),
    ],
)
def test_multiple_predictions(model, sample, expected):
    prediction = model.predict(sample)[0]
    assert prediction == expected
