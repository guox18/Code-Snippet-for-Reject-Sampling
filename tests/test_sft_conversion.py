from tools.convert_batch_rft_complete_to_sft import make_sample, parse_response_counts, stable_id


def test_response_counts_are_sorted_and_unique():
    assert parse_response_counts("4,1,2,4") == [1, 2, 4]


def test_stable_ids_are_reproducible():
    assert stable_id("q1", 1, 4) == stable_id("q1", 1, 4)
    assert stable_id("q1", 1, 4) != stable_id("q1", 2, 4)


def test_messages_output_is_framework_neutral():
    sample = make_sample("Question", "Answer", "q1", 1, 2, "messages")
    assert sample["messages"] == [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer"},
    ]
    assert sample["r_bucket"] == 2
