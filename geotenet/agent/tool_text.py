"""Fitting a tool's text output to what the executor is shown: whole rows, list elements or sentences, with a note."""
import re

PROSE_LIMIT = 3000
LIST_LIMIT = 8000
NOTE_ROOM = 90            # characters kept free for the note
DATA_LINE = re.compile(r"\d")


def _elements(body):
    """Top-level elements of a list body "a, [b, c], d" -> ["a", "[b, c]", "d"] (brackets and quotes respected)."""
    out, depth, start, quote = [], 0, 0, None
    for i, ch in enumerate(body):
        if quote:
            quote = None if ch == quote else quote
        elif ch in "\"'":
            quote = ch
        elif ch in "[({":
            depth += 1
        elif ch in "])}":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(body[start:i])
            start = i + 1
    tail = body[start:]
    if tail.strip():
        out.append(tail)
    return out


def _outer_list(text):
    """(prefix, body, suffix) of the longest top-level [...] in the text, or None."""
    start = text.find("[")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                return text[:start + 1], text[start + 1:i], text[i:]
    return text[:start + 1], text[start + 1:], ""


def _fit_list(text, budget):
    """The text with its main list cut to whole elements within budget: (text, shown, total) or None."""
    parts = _outer_list(text)
    if parts is None:
        return None
    prefix, body, suffix = parts
    elements = _elements(body)
    if len(elements) < 2:
        return None
    room = budget - len(prefix) - 1
    kept, used = [], 0
    for element in elements:
        add = len(element) + (1 if kept else 0)
        if used + add > room:
            break
        kept.append(element)
        used += add
    if not kept:
        return None
    closing = "]" if suffix.startswith("]") or not suffix else ""
    return prefix + ",".join(kept) + (" ...]" if closing else " ..."), len(kept), len(elements)


def kind(text):
    """'rows' (several lines, most of them data), 'list' (a bracketed list), or 'prose'."""
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) >= 5 and sum(bool(DATA_LINE.search(line)) for line in lines) >= 0.6 * len(lines):
        return "rows"
    parts = _outer_list(text)
    if parts and len(_elements(parts[1])) >= 5 and len(parts[1]) >= 0.5 * len(text):
        return "list"
    return "prose"


def fit(text, prose_limit=PROSE_LIMIT, list_limit=LIST_LIMIT):
    """(text to show, info). info is None when the text is shown whole, else a dict: kind, chars, shown, total, unit."""
    if not isinstance(text, str):
        return text, None
    form = kind(text)
    limit = list_limit if form in ("rows", "list") else prose_limit
    if len(text) <= limit:
        return text, None
    budget = limit - NOTE_ROOM
    if form == "rows":
        lines = text.split("\n")
        kept, used, partial = [], 0, None
        for line in lines:
            add = len(line) + (1 if kept else 0)
            if used + add > budget:
                fitted = _fit_list(line, budget - used - (1 if kept else 0))
                if fitted is not None:                     # a summary line holding a long list: its whole elements
                    kept.append(fitted[0])
                    partial = fitted[1:]
                break
            kept.append(line)
            used += add
        total = sum(1 for line in lines if line.strip())
        shown = sum(1 for line in kept if line.strip()) - (1 if partial else 0)
        info = dict(kind=form, chars=len(text), shown=shown, total=total, unit="lines")
        if partial:
            info.update(partial_items=partial[0], partial_total=partial[1])
        body = "\n".join(kept)
    elif form == "list":
        fitted = _fit_list(text, budget)
        if fitted is None:
            form = "prose"
        else:
            body, shown, total = fitted
            info = dict(kind=form, chars=len(text), shown=shown, total=total, unit="items")
    if form == "prose":
        budget = prose_limit - NOTE_ROOM
        head = text[:budget]
        ends = [m.end() for m in re.finditer(r"[.!?](?=\s)|\n", head)]
        cut = ends[-1] if ends and ends[-1] >= 0.7 * budget else (head.rfind(" ") if head.rfind(" ") > 0 else budget)
        body = head[:cut].rstrip()
        info = dict(kind=form, chars=len(text), shown=len(body), total=len(text), unit="characters")
    note = f"(output cut at the tool-text limit: {info['shown']} of {info['total']} {info['unit']} shown"
    note += (f" whole; the last line shows {info['partial_items']} of its {info['partial_total']} values)"
             if info.get("partial_items") else ")")
    return (body + "\n" + note if form == "rows" else body + " " + note), info
