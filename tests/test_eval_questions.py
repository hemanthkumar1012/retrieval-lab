from bench.handbook_bench import to_ask


def test_unanswerable_only_picks_the_questions_without_an_answer():
    asked = to_ask("unanswerable")
    assert len(asked) == 16
    assert not any(answerable for _, answerable in asked)


def test_the_two_kinds_add_up_to_all():
    assert to_ask() == to_ask("answerable") + to_ask("unanswerable")
    assert len(to_ask()) == 48
