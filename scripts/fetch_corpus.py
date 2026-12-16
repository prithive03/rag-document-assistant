"""Download the demo corpus: 42 Python Enhancement Proposals (public domain / CC0).

The repo already ships these files in data/corpus/. Run this only to refresh them.
"""
import pathlib
import urllib.request

PEPS = """0008 0020 0257 0343 0318 0484 0492 0498 0526 0557 0563 0572 0585 0589 0593
0604 0612 0614 0616 0618 0634 0636 0646 0654 0655 0657 0673 0675 0681 0692 0695 0696
0701 0703 0709 0723 0750 0765 3107 3119 3156 3333""".split()

URL = "https://raw.githubusercontent.com/python/peps/main/peps/pep-{n}.rst"


def main() -> None:
    out = pathlib.Path(__file__).resolve().parent.parent / "data" / "corpus"
    out.mkdir(parents=True, exist_ok=True)
    for n in PEPS:
        target = out / f"pep-{n}.rst"
        with urllib.request.urlopen(URL.format(n=n), timeout=30) as resp:
            target.write_bytes(resp.read())
        print("saved", target.name)


if __name__ == "__main__":
    main()
