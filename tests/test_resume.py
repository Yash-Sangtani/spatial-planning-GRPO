from spatial_planning.resume import append_jsonl, read_jsonl, repair_jsonl


def test_append_and_read(tmp_path):
    p = tmp_path / "log.jsonl"
    append_jsonl(p, [{"a": 1}])
    append_jsonl(p, [{"a": 2}, {"a": 3}])
    assert [r["a"] for r in read_jsonl(p)] == [1, 2, 3]


def test_missing_file_is_empty(tmp_path):
    assert read_jsonl(tmp_path / "none.jsonl") == []


def test_torn_last_line_is_dropped_and_repaired(tmp_path):
    p = tmp_path / "log.jsonl"
    append_jsonl(p, [{"a": 1}])
    with open(p, "a") as f:
        f.write('{"a": 2, "b"')          # hard stop mid-write
    assert read_jsonl(p) == [{"a": 1}]
    repair_jsonl(p)
    append_jsonl(p, [{"a": 3}])
    assert read_jsonl(p) == [{"a": 1}, {"a": 3}]
