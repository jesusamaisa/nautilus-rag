"""Turn the result of an AquaVision video analysis into a short report with literature."""

from collections.abc import Mapping
from dataclasses import dataclass

from nautilus.service import Answer, Assistant

TOPICS = {
    "en": {
        "How far can the counts be trusted?": (
            "What limits the reliability of automatic detection of animals in underwater video?"
        ),
        "Does the image quality matter?": (
            "How do turbidity, colour cast and image enhancement affect underwater object "
            "detection?"
        ),
        "How else can the site be monitored?": (
            "Which sensors other than cameras are used to monitor fish and marine animals?"
        ),
    },
    "tr": {
        "Sayımlara ne kadar güvenilir?": (
            "Su altı videosunda hayvanların otomatik tespitinin güvenilirliğini ne sınırlar?"
        ),
        "Görüntü kalitesi önemli mi?": (
            "Bulanıklık, renk kayması ve görüntü iyileştirme su altı nesne tespitini nasıl etkiler?"
        ),
        "Alan başka nasıl izlenebilir?": (
            "Balıkları ve deniz canlılarını izlemek için kamera dışında hangi algılayıcılar "
            "kullanılır?"
        ),
    },
}


@dataclass(frozen=True)
class Section:
    """A heading of the report with its cited answer."""

    title: str
    answer: Answer


def observation(counts: Mapping[str, int], seconds: float, language: str) -> str:
    """State what was counted. Plain code writes the numbers, so no model can change them."""
    total = sum(counts.values())
    listed = ", ".join(f"{n} {name.replace('_', ' ')}" for name, n in counts.items())
    if language == "tr":
        return f"{seconds:.0f} saniyelik videoda {total} hayvan sayıldı: {listed or 'yok'}."
    return f"{total} animals were counted in {seconds:.0f} seconds of video: {listed or 'none'}."


def write(
    assistant: Assistant, counts: Mapping[str, int], seconds: float, language: str
) -> tuple[str, list[Section]]:
    """The observation and what the papers say about interpreting it."""
    sections = [
        Section(title, assistant.ask(question, language=language))
        for title, question in TOPICS[language].items()
    ]
    return observation(counts, seconds, language), sections
