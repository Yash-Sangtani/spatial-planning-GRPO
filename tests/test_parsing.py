from spatial_planning.parsing import extract_answer, parse_moves


def test_reads_after_think():
    text = "<think>maybe <answer>L</answer></think>\n<answer>R U</answer>"
    assert extract_answer(text) == "R U"


def test_unclosed_think_is_none():
    assert extract_answer("<think>still thinking <answer>R</answer>") is None


def test_no_think_block():
    assert extract_answer("plan: <answer>R,R,U</answer>") == "R,R,U"


def test_last_answer_wins():
    assert extract_answer("<answer>L</answer> no wait <answer>R</answer>") == "R"


def test_missing_answer():
    assert extract_answer("R R U") is None


def test_parse_moves_formats():
    assert parse_moves("R R U") == ["R", "R", "U"]
    assert parse_moves("r,r, u") == ["R", "R", "U"]
    assert parse_moves("RRU") == ["R", "R", "U"]
    assert parse_moves("") == []


def test_parse_moves_rejects_words():
    assert parse_moves("RIGHT UP") is None
    assert parse_moves("R R X") is None
    assert parse_moves(None) is None
