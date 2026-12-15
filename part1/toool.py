import random
from collections.abc import Iterable, Sized


def mean(xs: Iterable[float]) -> float:
    xs = xs if isinstance(xs, Sized) else tuple(xs)
    return sum(xs) / len(xs)


def dis(sent: list[list], pos: list[int] | None = None) -> float:
    if pos is None:
        pos = list(range(len(sent) + 1))
    total, count = 0, 0
    for token in sent:
        head = token[4]
        if head == 0:
            continue
        total += abs(pos[token[0]] - pos[head])
        count += 1
    return total / count


def shuffledis(sent: list) -> float:
    n = len(sent)
    pos = [0] + random.sample(range(1, n + 1), n)

    return dis(sent, pos)


def proshuffledis(sent: list) -> float:
    n = len(sent)
    children = [[i] for i in range(n + 1)]
    root = 0
    for w in sent:
        head = w[4]
        if head == 0:
            root = w[0]
        else:
            children[head].append(w[0])

    pos = [0] * (n + 1)
    idx = 0

    def visit(u: int) -> None:
        nonlocal idx
        nodes = children[u]
        if len(nodes) == 1:
            idx += 1
            pos[u] = idx
            return

        random.shuffle(nodes)
        for v in nodes:
            if v == u:
                idx += 1
                pos[u] = idx
            else:
                visit(v)

    if root:
        visit(root)

    return dis(sent, pos)
