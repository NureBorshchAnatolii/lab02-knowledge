import json

from eval.citations import check_citations, check_trace_file

OBS = [
    '<fragment source="[[Метод STAR#Скільки місця віддавати кожній частині]]" path="a.md" distance="0.2">текст</fragment>',
    '<note source="[[Сім кроків розв\'язання coding-задачі]]" path="b.md" tags="" links="none">текст</note>',
]


def test_exact_citation_is_valid():
    answer = "Дії важливіші [[Метод STAR#Скільки місця віддавати кожній частині]]."
    result = check_citations(answer, OBS)
    assert result["cited"] == 1 and result["valid"] == 1 and result["grounded"] is True


def test_alias_is_ignored():
    answer = "Див. [[Метод STAR#Скільки місця віддавати кожній частині|STAR]]."
    assert check_citations(answer, OBS)["grounded"] is True


def test_note_level_link_is_accepted_when_the_note_was_retrieved():
    assert check_citations("Так [[Метод STAR]].", OBS)["grounded"] is True
    assert check_citations("Так [[Сім кроків розв'язання coding-задачі]].", OBS)["grounded"] is True


def test_invented_source_is_reported():
    result = check_citations("Факт [[Вигадана нотатка#Розділ]].", OBS)
    assert result["grounded"] is False and result["invalid"] == ["Вигадана нотатка#Розділ"]


def test_one_invented_source_among_valid_ones_fails_the_answer():
    answer = "[[Метод STAR#Скільки місця віддавати кожній частині]] і [[Вигадана#Х]]"
    result = check_citations(answer, OBS)
    assert (result["cited"], result["valid"], result["grounded"]) == (2, 1, False)


def test_no_citations_with_retrieved_sources_is_not_grounded():
    assert check_citations("Відповідь без посилань.", OBS)["grounded"] is False


def test_no_citations_and_no_sources_is_undefined():
    assert check_citations("У базі немає інформації.", ["NOT_FOUND: ..."])["grounded"] is None


def test_none_inputs_are_tolerated():
    assert check_citations(None, [None])["cited"] == 0


def test_trace_file_is_checked(tmp_path):
    trace = {"final_answer": "Так [[Метод STAR#Скільки місця віддавати кожній частині]].",
             "trace": [{"observation": OBS[0]}, {"observation": None}]}
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(trace, ensure_ascii=False), encoding="utf-8")
    assert check_trace_file(str(path))["grounded"] is True
