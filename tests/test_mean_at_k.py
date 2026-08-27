import pytest

from tools.summarize_mean_at_k import summarize


def test_mean_at_k_aggregates_by_train_seed():
    records = [
        {
            "domain": "Math",
            "teacher": "T",
            "student": "S",
            "method": "RS",
            "r": 2,
            "seed": 42,
            "judge_scores": [1, 1, 1, 0],
        },
        {
            "domain": "Math",
            "teacher": "T",
            "student": "S",
            "method": "RS",
            "r": 2,
            "seed": 43,
            "judge_scores": [1, 0, 0, 0],
        },
    ]
    row = summarize(records, k=4)[0]
    assert row["num_seeds"] == 2
    assert row["mean@4"] == pytest.approx(0.5)
    assert row["std@4"] == pytest.approx(0.3535533906)


def test_mean_at_k_rejects_non_judge_scores():
    with pytest.raises(ValueError):
        summarize(
            [
                {
                    "domain": "Math",
                    "teacher": "T",
                    "student": "S",
                    "method": "RS",
                    "r": 1,
                    "seed": 42,
                    "judge_scores": ["A"],
                }
            ],
            k=1,
        )
