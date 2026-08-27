from tools.prepare_supergpqa_domain import split_name_from_hash


def test_hash_split_is_deterministic():
    ratios = (0.70, 0.15, 0.15)
    assert split_name_from_hash("abc", 42, ratios) == split_name_from_hash(
        "abc", 42, ratios
    )
