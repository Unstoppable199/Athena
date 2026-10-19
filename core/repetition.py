"""
Runaway repetition in model replies.

Small local models sometimes fall into a loop: asked to "sing along
line by line", qwen3:8b numbered the same two lines thirty times, and
kept going until the length limit cut it off. Worse, that reply then
sat in the conversation history, and every later turn copied it - told
"you wrote all the lines the same", it apologised and wrote them the
same again, 134 lines with 4 distinct, every time it was tried.

collapse_repeats() keeps the first occurrence of a block that repeats
back to back and drops the copies. It is applied to replies before they
are shown and to old replies before they are sent back to the model, so
one bad answer can no longer poison the rest of a conversation.
"""

import re


# A block has to repeat this many times in a row to count as a loop.
# Songs and lists legitimately repeat a chorus twice; three identical
# blocks back to back is the model stuck, not the song.
_MIN_REPEATS = 3

# Longest block (in non-empty lines) that is looked for.
_MAX_PERIOD = 8

# "Line 12:" and "12." labels differ between copies of the same block,
# so they are ignored when comparing.
_LABEL = re.compile(r"^\s*(?:line\s*\d+\s*[:.)-]|\d+\s*[:.)-])\s*", re.IGNORECASE)


def _key(line: str) -> str:
    return " ".join(_LABEL.sub("", line).lower().split())


def collapse_repeats(text: str):
    """(text with looped blocks reduced to one copy, whether any were).

    Blank lines are kept where they were, but do not count toward a
    block, so the same verse with or without a gap still matches.
    """

    if not text:
        return text, False

    lines = text.split("\n")

    # Units of comparison: each non-empty line, with any label-only line
    # ("Line 3:") attached to the line it introduces. Compared line by
    # line, the labels shifted every block out of step with the next.
    #
    # Code never collapses: three closing braces or "</div>" lines in a
    # row are structure, not a loop. Lines inside a ``` fence, indented
    # lines, and single-token lines ("}", "</div>", "end") each get a
    # key that matches nothing. The loops this is for are sentences.
    units = []
    pending = []
    in_fence = False
    for i, line in enumerate(lines):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            units.append(([i], object()))
            continue
        if not line.strip():
            continue
        pending.append(i)
        key = _key(line)
        if not key:
            continue
        if in_fence or line[:1] in (" ", "\t") or " " not in key:
            key = object()
        units.append((pending, key))
        pending = []
    if pending:
        units.append((pending, ""))

    keys = [key for _, key in units]

    drop = set()
    position = 0

    while position < len(keys):
        collapsed_here = False

        for period in range(1, _MAX_PERIOD + 1):
            block = keys[position:position + period]

            if len(block) < period:
                break

            repeats = 1
            while keys[position + repeats * period:position + (repeats + 1) * period] == block:
                repeats += 1

            if repeats >= _MIN_REPEATS:
                # Keep the first copy, drop every copy after it.
                for index in range(position + period, position + repeats * period):
                    drop.update(units[index][0])
                position += repeats * period
                collapsed_here = True
                break

        if not collapsed_here:
            position += 1

    if not drop:
        return text, False

    kept = [line for i, line in enumerate(lines) if i not in drop]

    # Dropped blocks leave runs of blank lines behind.
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()

    return cleaned, True
