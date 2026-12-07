import csv
import json
from pathlib import Path


def fmap(f, *args) -> list:
    return list(map(f, *args))


def lfilter(f, xs) -> list:
    return list(filter(f, xs))


def jsonl(t) -> str:
    return json.dumps(t, ensure_ascii=False)


def readjsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return fmap(json.loads, filter(str.strip, f))


def csvread(csvpath: Path) -> list:
    with csvpath.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def csvwrite(file: Path, rows: list[dict], fieldnames: list[str]):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def safewrite(file: Path, content):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content, encoding="utf-8")


# scan :: (s -> x -> (s, y)) -> s -> [x] -> [y]
def scan(acclambda, acc, iterable) -> list:
    return [((t := acclambda(acc, x))[1], acc := t[0])[0] for x in iterable]
