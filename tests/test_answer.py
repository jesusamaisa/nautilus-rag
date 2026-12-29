from nautilus import answer
from nautilus.answer import Passage


def test_citations_before_and_after_the_full_stop():
    found = answer.split_reply("One fact [1]. Another fact. [2][3] Third [2, 1].", 3)
    assert [(s.text, s.sources) for s in found] == [
        ("One fact.", (1,)),
        ("Another fact.", (2, 3)),
        ("Third.", (2, 1)),
    ]


def test_citation_of_a_passage_that_does_not_exist_is_dropped():
    assert answer.split_reply("Invented source [9].", 3)[0].sources == ()


def test_refusal():
    assert answer.is_refusal("NOT_FOUND")
    assert answer.is_refusal(" not found.")
    assert answer.is_refusal("")
    assert answer.is_refusal("The passages do not contain the depth rating [1].")
    assert answer.is_refusal("Verilen parçalar batarya süresi hakkında bilgi içermiyor.")
    assert not answer.is_refusal("CLAHE limits the contrast [1].")
    # A caveat after an answer does not make it a refusal.
    assert not answer.is_refusal("It is 4 knots [1]. The passages do not mention the depth.")


def test_language():
    assert answer.detect_language("Su altı görüntülerinde renk neden kaybolur?") == "tr"
    assert answer.detect_language("CLAHE ile Retinex arasindaki fark nedir?") == "tr"
    assert answer.detect_language("Why do underwater images lose colour?") == "en"


def test_prompt_numbers_the_passages():
    passage = Passage(7, "x", "Sonar survey", 4, "2 Data", "Text of the passage.", 0.9)
    system, user = answer.build_messages("What is sonar?", [passage, passage], "tr")
    assert "Turkish" in system["content"]
    assert "[2] Sonar survey, page 4" in user["content"]
    assert user["content"].endswith("Question: What is sonar?")
