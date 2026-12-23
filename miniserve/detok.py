"""Turns tokens into text as they arrive, without ever showing half a character."""


class Detokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.start = 0  # decoding from a few tokens back keeps spacing right
        self.sent = 0  # tokens whose text has been returned

    def _new_text(self) -> str:
        old = self.tokenizer.decode(self.ids[self.start : self.sent], skip_special_tokens=True)
        return self.tokenizer.decode(self.ids[self.start :], skip_special_tokens=True)[len(old) :]

    def push(self, token: int) -> str:
        """Return the text this token completes, or "" while a character is unfinished."""
        self.ids.append(token)
        text = self._new_text()
        if not text or text.endswith("\ufffd"):
            return ""
        self.start, self.sent = self.sent, len(self.ids)
        return text

    def flush(self) -> str:
        """Return held-back text at the end, minus a character that never completed."""
        return self._new_text().rstrip("\ufffd")
