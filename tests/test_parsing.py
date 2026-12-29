from nautilus.parsing import (
    drop_references,
    drop_running_lines,
    is_heading,
    join_lines,
    normalise,
)


def test_word_broken_at_line_end_is_joined():
    lines = [normalise("underwater im\ufffe"), normalise("ages are blue")]
    assert join_lines(lines)[0] == "underwater images are blue"


def test_real_hyphen_survives_the_line_break():
    assert join_lines(["a high-", "resolution sonar"])[0] == "a high-resolution sonar"


def test_ligatures_and_control_characters_are_resolved():
    assert normalise("e\ufb03cient \x00 \ue010sh") == "efficient sh"


def test_running_header_and_page_numbers_are_dropped():
    pages = [["Journal of Sonar 2024", f"Body text {w}", str(i)] for i, w in enumerate("abcd", 1)]
    assert drop_running_lines(pages) == [[f"Body text {w}"] for w in "abcd"]


def test_repeated_line_in_the_middle_of_a_page_is_kept():
    body = [f"line {w}" for w in "abcdefgh"]
    pages = [[*(x + str(p) * 9 for x in "xyz"), "same formula", *body] for p in range(4)]
    assert all("same formula" in page for page in drop_running_lines(pages))


def test_headings():
    for line in ("1 Introduction", "3.2.1. Training Data", "IV. EXPERIMENTS", "Abstract"):
        assert is_heading(line), line
    for line in (
        "evaluation.",
        "C. Li is with the School of Computer Science",
        "5 Forward step: For each i",
        "1 Hong Kong Agriculture, Fisheries",
        "2024 was the warmest year; it",
        "12.5 m",
    ):
        assert not is_heading(line), line


def test_sections_point_at_their_heading():
    text, sections = join_lines(["1 Introduction", "First.", "2 Method", "Second."])
    assert [text[s.start :].split("\n")[0] for s in sections] == ["1 Introduction", "2 Method"]


def test_reference_list_is_dropped_and_the_appendix_kept():
    pages = [
        ["Contents", "References 9", "References", "Appendix"],
        ["Body.", "References", "[1] A. Author. Title. 2020."],
        ["[2] B. Author. Title. 2021.", "Appendix A", "Details."],
    ]
    assert drop_references(pages) == [pages[0], ["Body."], ["Appendix A", "Details."]]
