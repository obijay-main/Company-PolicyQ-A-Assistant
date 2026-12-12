"""Markdown -> section chunks.

One chunk per top-level ``## N. Heading`` section. The chunk ``text`` is the raw
markdown body of the section, kept verbatim, so any quote taken from it is
guaranteed to appear in the source file.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

SECTION_RE = re.compile(r"^##\s+(\d+)\.\s*(.*)$")
H1_RE = re.compile(r"^#\s+(.*)$")


@dataclass
class Chunk:
    doc_id: str
    section: str
    heading: str
    title: str
    text: str


def _extract_title(lines: List[str]) -> str:
    for line in lines:
        m = H1_RE.match(line)
        if m:
            return m.group(1).strip()
    return ""


def chunk_text(doc_id: str, raw: str) -> List[Chunk]:
    lines = raw.splitlines()
    title = _extract_title(lines)
    chunks: List[Chunk] = []

    cur_section = None
    cur_heading = ""
    cur_body: List[str] = []

    def flush():
        if cur_section is not None:
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    section=cur_section,
                    heading=cur_heading,
                    title=title,
                    text="\n".join(cur_body).strip(),
                )
            )

    for line in lines:
        m = SECTION_RE.match(line)
        if m:
            flush()
            cur_section = m.group(1)
            cur_heading = m.group(2).strip()
            cur_body = []
        elif cur_section is not None:
            cur_body.append(line)

    flush()
    return chunks


def load_chunks(docs_dir) -> List[Chunk]:
    chunks: List[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        chunks.extend(chunk_text(path.stem, path.read_text(encoding="utf-8")))
    return chunks
