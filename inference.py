import time

import joblib
import pandas as pd

from teen_mental_health_utils import FEATURE_COLUMNS, MODEL_PATH


def main():
    model = joblib.load(MODEL_PATH)

    sample = pd.DataFrame(
        [
            {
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
        ],
        columns=FEATURE_COLUMNS,
    )

    iterations = 1000
    start_time = time.perf_counter()
    prediction = None
    for _ in range(iterations):
        prediction = model.predict(sample)
    latency_ms = ((time.perf_counter() - start_time) * 1000) / iterations

    print(f"Prediction: {prediction[0]}")
    print(f"Average latency over {iterations} runs: {latency_ms:.4f} ms")


if __name__ == "__main__":
    main()
