from spatial_planning.lengths import percentile, round_up, summarize


def _rec(n, solved=False, truncated=False, mode="think", d=1):
    return {"mode": mode, "difficulty": d, "n_tokens": n, "solved": solved, "truncated": truncated}


def test_percentile_nearest_rank():
    assert percentile([1, 2, 3, 4], 75) == 3
    assert percentile([10], 75) == 10


def test_round_up():
    assert round_up(1000) == 1024
    assert round_up(1024) == 1024


def test_summary_cap_and_censoring():
    recs = [_rec(500, True), _rec(900, True), _rec(1500), _rec(4096, truncated=True)]
    s = summarize(recs, max_tokens=4096)["think"]["all"]
    assert s["p75"] == 1500
    assert s["recommended_cap"] == 1536
    assert s["truncation_rate"] == 0.25
    assert not s["censored_warning"]
    assert s["caps"][1024] == {"finished": 0.5, "solved": 0.5}
    assert s["caps"][4096]["finished"] == 0.75


def test_censored_warning():
    recs = [_rec(4096, truncated=True)] * 3 + [_rec(100)]
    assert summarize(recs, 4096)["think"]["all"]["censored_warning"]
