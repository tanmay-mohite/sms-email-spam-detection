import html
import re

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

def clean_text(text):
    # Clean one SMS or email text. Used in training and in the prototype.
    if text is None:
        return ""
    text = html.unescape(str(text))
    text = _TAG_RE.sub(" ", text)                # remove HTML tags
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = _WS_RE.sub(" ", text).strip().lower() # normalize spaces and lowercase
    return text
