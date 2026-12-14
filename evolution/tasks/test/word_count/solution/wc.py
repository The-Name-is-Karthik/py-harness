from collections import Counter


def word_count(text):
    return dict(Counter(w.strip('.,!?').lower() for w in text.split() if w.strip('.,!?')))
