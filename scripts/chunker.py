#!/usr/bin/env python3
"""
Split RoutAura_Knowledge_Base.md into heading-aware chunks for Q&A generation.

Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


WORD_RE = re.compile(r"\b[\w’'-]+\b", re.UNICODE)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def word_count(value: str) -> int:
    return len(WORD_RE.findall(value))


@dataclass
class Section:
    level: int
    title: str
    path: List[str]
    blocks: List[str] = field(default_factory=list)

    @property
    def words(self) -> int:
        return word_count("\n\n".join(self.blocks))


def parse_markdown(markdown: str) -> List[Section]:
    """Parse Markdown into sections, retaining paragraph/list blocks."""
    sections: List[Section] = []
    heading_stack: List[str] = []
    current: Section | None = None
    block_lines: List[str] = []
    in_fence = False
    fence_marker = ""

    def flush_block() -> None:
        nonlocal block_lines
        if current is not None and block_lines:
            block = "\n".join(block_lines).strip()
            if block:
                current.blocks.append(block)
        block_lines = []

    for line in markdown.splitlines():
        fence_match = re.match(r"^\s*(```+|~~~+)", line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker[0]
            elif marker[0] == fence_marker:
                in_fence = False

        heading_match = HEADING_RE.match(line) if not in_fence else None
        if heading_match:
            flush_block()
            if current is not None:
                sections.append(current)

            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            heading_stack = heading_stack[: level - 1] + [title]
            current = Section(level=level, title=title, path=heading_stack.copy())
            continue

        if not in_fence and not line.strip():
            flush_block()
        elif current is not None:
            block_lines.append(line)

    flush_block()
    if current is not None:
        sections.append(current)

    return [section for section in sections if section.blocks]


def group_short_sibling_sections(
    sections: List[Section], min_words: int, target_words: int
) -> List[List[Section]]:
    """Merge short related sections while retaining their original headings."""
    groups: List[List[Section]] = []
    i = 0

    while i < len(sections):
        first = sections[i]
        if first.words >= min_words or first.level == 1:
            groups.append([first])
            i += 1
            continue

        group = [first]
        total = first.words
        j = i + 1

        while j < len(sections) and total < target_words:
            previous = group[-1]
            candidate = sections[j]

            is_child_of_previous = candidate.path[:-1] == previous.path
            is_sibling_of_first = (
                candidate.level == first.level
                and candidate.path[:-1] == first.path[:-1]
            )
            is_sibling_of_previous = (
                candidate.level == previous.level
                and candidate.path[:-1] == previous.path[:-1]
            )

            if not (is_child_of_previous or is_sibling_of_first or is_sibling_of_previous):
                break

            group.append(candidate)
            total += candidate.words
            j += 1

        if len(group) > 1:
            groups.append(group)
            i += len(group)
        else:
            groups.append([first])
            i += 1

    return groups


def split_oversized_block(block: str, max_words: int) -> List[str]:
    """Split an unusually long paragraph at sentence boundaries where possible."""
    if word_count(block) <= max_words:
        return [block]

    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", block)
    if len(sentences) <= 1:
        # Fallback for a long paragraph without recognizable sentence boundaries.
        words = block.split()
        return [
            " ".join(words[i : i + max_words])
            for i in range(0, len(words), max_words)
        ]

    pieces: List[str] = []
    current: List[str] = []
    current_words = 0

    for sentence in sentences:
        count = word_count(sentence)
        if current and current_words + count > max_words:
            pieces.append(" ".join(current))
            current = []
            current_words = 0
        current.append(sentence)
        current_words += count

    if current:
        pieces.append(" ".join(current))
    return pieces


def common_prefix(paths: List[List[str]]) -> List[str]:
    if not paths:
        return []
    prefix = paths[0].copy()
    for path in paths[1:]:
        limit = min(len(prefix), len(path))
        index = 0
        while index < limit and prefix[index] == path[index]:
            index += 1
        prefix = prefix[:index]
    return prefix


def heading_level(title: str, fallback: int) -> int:
    """Infer the original Markdown level for a repeated context heading."""
    if title.lower().startswith("part "):
        return 1
    match = re.match(r"\d+(?:\.\d+)*\b", title)
    if match:
        return min(title.split(" ", 1)[0].count(".") + 2, 6)
    return fallback


def section_heading_blocks(section: Section) -> List[str]:
    """Return the section's own heading and content as logical text blocks."""
    blocks = [f"{'#' * section.level} {section.title}"]
    content = section.blocks.copy()

    # Keep a colon-ended introduction attached to the list/table-like block
    # that completes it. This avoids chunks ending with phrases such as
    # "The application therefore combines several technologies:".
    merged: List[str] = []
    i = 0
    while i < len(content):
        current = content[i]
        if (
            current.rstrip().endswith(":")
            and i + 1 < len(content)
            and re.match(r"^(?:[-*+]\s|\d+[.)]\s|\|)", content[i + 1].lstrip())
        ):
            current = current + "\n\n" + content[i + 1]
            i += 1
        merged.append(current)
        i += 1

    for block in merged:
        blocks.extend(split_oversized_block(block, 350))
    return blocks


def build_chunks(
    sections: List[Section],
    target_words: int = 200,
    min_words: int = 80,
    max_words: int = 350,
) -> List[dict]:
    """Build heading-aware chunks without separating logical section units."""
    # Retain the related-section grouping strategy, but chunk only at section
    # boundaries unless an individual section itself exceeds max_words.
    section_groups = group_short_sibling_sections(sections, min_words, target_words)
    ordered_sections = [section for group in section_groups for section in group]

    chunks: List[dict] = []
    chunk_number = 1
    current_text_blocks: List[str] = []
    current_sections: List[Section] = []
    current_words = 0

    def metadata_for(items: List[Section], text: str) -> dict:
        unique: List[Section] = []
        seen = set()
        for item in items:
            key = (item.level, item.title, tuple(item.path))
            if key not in seen:
                seen.add(key)
                unique.append(item)

        paths = [item.path for item in unique]
        path = common_prefix(paths)
        if len(unique) == 1:
            path = unique[0].path

        part_number = None
        for item in unique:
            for heading in item.path:
                match = re.match(r"Part\s+(\d+)", heading, re.IGNORECASE)
                if match:
                    part_number = int(match.group(1))
                    break
            if part_number is not None:
                break

        numbered_sections = []
        for item in unique:
            match = re.match(r"(\d+(?:\.\d+)+)\b", item.title)
            if match and match.group(1) not in numbered_sections:
                numbered_sections.append(match.group(1))

        return {
            "chunk_id": f"CH_{chunk_number:04d}",
            "chunk_index": chunk_number,
            "source_part": part_number,
            "source_section": numbered_sections[0] if numbered_sections else None,
            "source_sections": numbered_sections,
            "heading_path": path,
            "included_sections": [item.title for item in unique],
            "word_count": word_count(text),
            "text": text,
        }

    def emit() -> None:
        nonlocal chunk_number, current_text_blocks, current_sections, current_words
        if not current_text_blocks:
            return
        text = "\n\n".join(current_text_blocks)
        chunks.append(metadata_for(current_sections, text))
        chunk_number += 1
        current_text_blocks = []
        current_sections = []
        current_words = 0

    for section in ordered_sections:
        section_blocks = section_heading_blocks(section)
        section_words = sum(word_count(block) for block in section_blocks)

        # A complete subsection (including its heading and all short scenario
        # turns) stays together whenever it fits within the maximum size.
        if section_words <= max_words:
            if current_text_blocks and current_words + section_words > target_words:
                emit()
            current_text_blocks.extend(section_blocks)
            current_sections.append(section)
            current_words += section_words
            continue

        # For a genuinely long section, split only between logical blocks and
        # repeat its parent/section headings at the start of each continuation.
        emit()
        parent_titles = section.path[:-1]
        context_headings = [
            f"{'#' * heading_level(title, section.level)} {title}"
            for title in parent_titles
        ]
        own_heading = section_blocks[0]
        content_blocks = section_blocks[1:]
        continuation_blocks: List[str] = []
        continuation_words = 0

        def emit_continuation() -> None:
            nonlocal continuation_blocks, continuation_words
            if not continuation_blocks:
                return
            text_blocks = context_headings + [own_heading] + continuation_blocks
            text = "\n\n".join(text_blocks)
            chunks.append(metadata_for([section], text))
            nonlocal chunk_number
            chunk_number += 1
            continuation_blocks = []
            continuation_words = 0

        for block in content_blocks:
            count = word_count(block)
            context_cost = sum(word_count(x) for x in context_headings) + word_count(own_heading)
            if continuation_blocks and continuation_words + count + context_cost > max_words:
                emit_continuation()
            continuation_blocks.append(block)
            continuation_words += count
        emit_continuation()

    emit()
    return chunks

def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk the RoutAura Markdown knowledge base.")
    parser.add_argument(
        "--input",
        default="knowledge_base/routaura_knowledge_base.md",
        help="Path to the source Markdown file.",
    )
    parser.add_argument(
        "--output",
        default="data/chunks/knowledge_chunks.json",
        help="Path for the generated JSON file.",
    )
    parser.add_argument("--target-words", type=int, default=200)
    parser.add_argument("--min-words", type=int, default=80)
    parser.add_argument("--max-words", type=int, default=350)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise SystemExit(
            f"Input file not found: {input_path}\n"
            "Pass its location with --input, or place it in knowledge_base/."
        )

    markdown = input_path.read_text(encoding="utf-8")
    sections = parse_markdown(markdown)
    chunks = build_chunks(
        sections,
        target_words=args.target_words,
        min_words=args.min_words,
        max_words=args.max_words,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    counts = [chunk["word_count"] for chunk in chunks]
    print(f"Source: {input_path}")
    print(f"Sections with content: {len(sections)}")
    print(f"Chunks created: {len(chunks)}")
    if counts:
        print(f"Total chunked words: {sum(counts)}")
        print(f"Average words per chunk: {sum(counts) / len(counts):.1f}")
        print(f"Smallest chunk: {min(counts)} words")
        print(f"Largest chunk: {max(counts)} words")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
