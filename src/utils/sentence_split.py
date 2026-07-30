from typing import List
import spacy

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["ner", "tagger", "parser", "lemmatizer"])
        _nlp.enable_pipe("senter")
    return _nlp


def split_sentences(text: str) -> List[str]:
    if not text or not text.strip():
        return []
    nlp = _get_nlp()
    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents if sent.text.strip()]


def prepend_title(sentences: List[str], title: str) -> List[str]:
    """Fold the passage title into the first sentence as ``f"{title}\\n{sent_0}"``.

    The compressor treats sentences as the atomic keep/drop units, so the title is
    merged into the first sentence rather than added as its own unit: the encoder
    always sees the title for context, the sentence count (and thus SFT labels / RL
    actions) is unchanged, and the title survives compression iff the first
    sentence is kept. No-op when the title is empty or there are no sentences,
    mirroring ``f"{title}\\n{text}" if title else text``. Returns a new list; the
    input is not mutated.
    """
    if not title or not title.strip() or not sentences:
        return sentences
    return [f"{title}\n{sentences[0]}", *sentences[1:]]
