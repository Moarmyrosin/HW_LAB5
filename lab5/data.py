"""Validate the course manifests and keep matching posts in the same fold."""

import argparse
import csv
import hashlib
import html
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


DEFAULT_ROOT = Path("project5")
LABELS = ("negative", "neutral", "positive")
SEED = 42


@dataclass(frozen=True)
class Post:
    guid: str
    tag: str
    text: str
    image: Path
    digest: str
    encoding: str


def read_text(raw: bytes) -> tuple[str, str]:
    try:
        text, encoding = raw.decode("utf-8-sig"), "utf8"
    except UnicodeDecodeError:
        text, encoding = raw.decode("gb18030"), "gb18030"
    text = html.unescape(text)
    text = re.sub(r"https?://\S+|www\.\S+", "http", text, flags=re.I)
    text = re.sub(r"(?<!\w)@\w+", "@user", text)
    return " ".join(text.split()), encoding


def data_directory(root: Path) -> Path:
    """Support both 'extract here' and 'extract into project5' layouts."""
    files = ("train.txt", "test_without_label.txt")
    for folder in (root, root / "project5"):
        if (folder / "data").is_dir() and all((folder / f).is_file() for f in files):
            return folder
    raise FileNotFoundError(
        f"Expected data/, train.txt and test_without_label.txt under {root} or "
        f"{root / 'project5'}. Pass --data PATH to point to the course files."
    )


def load_posts(root: Path) -> tuple[list[Post], list[Post]]:
    root = data_directory(root)
    seen = set()
    train, test = [], []
    for name, output, allowed in (
        ("train.txt", train, LABELS),
        ("test_without_label.txt", test, ("null",)),
    ):
        with (root / name).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader, None) != ["guid", "tag"]:
                raise ValueError(f"Expected guid,tag header in {name}")
            for guid, tag in reader:
                if not re.fullmatch(r"[0-9]+", guid) or guid in seen or tag not in allowed:
                    raise ValueError(f"Invalid or duplicate record in {name}: {guid},{tag}")
                seen.add(guid)
                path = root / "data" / guid
                text, encoding = read_text(path.with_suffix(".txt").read_bytes())
                image = path.with_suffix(".jpg")
                digest = hashlib.sha256(image.read_bytes()).hexdigest()
                output.append(Post(guid, tag, text, image, digest, encoding))
        if not output:
            raise ValueError(f"Empty manifest: {name}")
    return train, test


def make_groups(posts: list[Post]) -> np.ndarray:
    """Union transitive duplicates by cleaned text OR exact image bytes."""
    parent = list(range(len(posts)))
    seen = {}

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, post in enumerate(posts):
        for key in (("text", post.text.casefold()), ("image", post.digest)):
            if key[1]:
                j = seen.setdefault(key, i)
                parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(posts))])


def make_split(posts: list[Post]):
    y = np.array([LABELS.index(p.tag) for p in posts])
    groups = make_groups(posts)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, valid = next(splitter.split(y, y, groups))
    return y, groups, train, valid


def audit(posts: list[Post], test: list[Post]) -> dict:
    y, groups, train, valid = make_split(posts)
    if set(groups[train]) & set(groups[valid]):
        raise ValueError("A duplicate group crosses the validation boundary")

    def counts(indices):
        return {label: int((y[indices] == i).sum()) for i, label in enumerate(LABELS)}

    return {
        "seed": SEED,
        "labeled": len(posts),
        "unlabeled": len(test),
        "train": counts(train),
        "validation": counts(valid),
        "labeled_unique_texts": len({p.text.casefold() for p in posts}),
        "labeled_unique_images": len({p.digest for p in posts}),
        "labeled_groups": len(set(groups)),
        "largest_group": int(np.bincount(groups).max()),
        "encodings": dict(Counter(p.encoding for p in posts + test)),
        "validation_guid_sha256": hashlib.sha256(
            "\n".join(posts[i].guid for i in valid).encode()
        ).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    print(json.dumps(audit(*load_posts(args.data)), indent=2))
