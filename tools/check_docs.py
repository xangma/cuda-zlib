# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT
"""Check local Markdown links and Python example syntax without CUDA."""

from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
GITHUB_MAIN = "https://github.com/xangma/cuda-zlib/blob/main/"


def headings(path):
    # The guides use simple, unique ATX headings for internal links.
    titles = re.findall(r"^#{1,6} +(.+)$", path.read_text(encoding="utf-8"), re.M)
    return {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in titles}


def main():
    errors = []
    links = examples = 0
    for folder in (ROOT, ROOT / "examples", ROOT / "benchmarks", ROOT / "experiments"):
        for page in sorted(folder.glob("*.md")):
            name = page.relative_to(ROOT)
            text = page.read_text(encoding="utf-8")
            for block in re.finditer(r"^```python\n(.*?)^```", text, re.M | re.S):
                line = text.count("\n", 0, block.start(1))
                compile("\n" * line + block[1], str(name), "exec")
                examples += 1
            prose = re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)
            for link in re.findall(r"\]\(([^\s)]+)\)", prose):
                url = urlsplit(link.removeprefix(GITHUB_MAIN))
                if url.scheme or url.netloc:
                    continue
                base = ROOT if link.startswith(GITHUB_MAIN) else page.parent
                target = (base / unquote(url.path)).resolve() if url.path else page
                links += 1
                if not target.is_relative_to(ROOT) or not target.exists():
                    errors.append(f"{name}: missing target {link}")
                elif (url.fragment and target.suffix == ".md"
                      and unquote(url.fragment) not in headings(target)):
                    errors.append(f"{name}: missing heading {link}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked {links} local links and syntax of {examples} Python examples.")


if __name__ == "__main__":
    main()
