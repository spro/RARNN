"""A readable way to write a labelled sentence:

    [% [%sequence please [%action [%setLightState turn [%light_state [@off off]] ...

Every bracket opens with a label from the grammar and covers the words inside it.
"""

import re

from rarnn.data import Example, Tree, tokenize


class MarkupError(ValueError):
    pass


def allowed_children(grammar):
    """The labels that can appear directly inside each label."""

    def children(definition):
        found = set()
        for sequence in definition:
            for token in sequence:
                key = token.key.removesuffix("?")
                # The grammar can mention things it doesn't define, in unused branches
                if key[0] not in "%$@" or grammar[key] is None:
                    continue
                found |= children(grammar[key]) if grammar[key].passthrough else {key}
        return found

    # Values and refs are leaves, whatever the grammar builds them from
    return {
        d.key: children(d) if d.type == "phrase" else set()
        for d in grammar
        if d.type in ("phrase", "value", "ref")
    }


def to_markup(example):
    def visit(node):
        parts, position = [node.key], node.start
        for child in node.children:
            parts += [*example.words[position : child.start], visit(child)]
            position = child.end
        parts += example.words[position : node.end]
        return f"[{' '.join(parts)}]"

    return visit(example.tree)


def from_markup(text, allowed):
    """Read markup, checking it against `allowed` from `allowed_children`."""
    words, stack, root = [], [], None
    for token in re.findall(r"\[[%$@]\w*|[\[\]]|[^\[\]]+", text.strip()):
        if token == "[":
            raise MarkupError("bracket without a label")
        if token.startswith("["):
            node = Tree(token[1:], len(words), len(words))
            if stack:
                parent = stack[-1]
                if node.key not in allowed.get(parent.key, ()):
                    raise MarkupError(f"{node.key} can't be inside {parent.key}")
                parent.children.append(node)
            elif root is None and node.key == "%":
                root = node
            else:
                raise MarkupError("must be a single [% ...]")
            stack.append(node)
        elif not stack:
            raise MarkupError("text outside the brackets")
        elif token == "]":
            node = stack.pop()
            node.end = len(words)
            if node.start == node.end:
                raise MarkupError(f"{node.key} has no words")
            if allowed[node.key] and not node.children:
                raise MarkupError(f"{node.key} has no parts")
        else:
            words += tokenize(token)
    if stack or root is None:
        raise MarkupError("missing a closing bracket")
    return Example(words, root)
