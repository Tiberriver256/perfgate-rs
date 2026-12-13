"""Shared Rust lexical masking, delimiter matching, and recursive glob helpers."""

from __future__ import annotations

import re

_GLOB_CACHE: dict[str, re.Pattern[str]] = {}


def mask_rust_comments_and_strings(source: str) -> str:
    """Replace comments and string/raw-string/char literal contents with spaces.

    Preserves exact string length and all newline (`\\n`) positions so line/column
    offsets match the original source 1-to-1.
    """
    n = len(source)
    out = list(source)
    i = 0
    while i < n:
        ch = source[i]
        # Line comment: // ...
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and source[i] != "\n":
                out[i] = " "
                i += 1
            continue
        # Block comment (supports Rust nesting): /* ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                else:
                    if source[i] != "\n":
                        out[i] = " "
                    i += 1
            continue
        # Raw string: r"...", r#"..."#, br"...", br#"..."#, cr"..."
        if ch in ("r", "b", "c"):
            j = i
            if ch in ("b", "c") and j + 1 < n and source[j + 1] == "r":
                j += 1
            if source[j] == "r":
                prev_ok = i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_")
                if prev_ok:
                    k = j + 1
                    hashes = 0
                    while k < n and source[k] == "#":
                        hashes += 1
                        k += 1
                    if k < n and source[k] == '"':
                        for p in range(i, k + 1):
                            if out[p] != "\n":
                                out[p] = " "
                        i = k + 1
                        while i < n:
                            if source[i] == '"':
                                match_hashes = True
                                for h in range(hashes):
                                    if i + 1 + h >= n or source[i + 1 + h] != "#":
                                        match_hashes = False
                                        break
                                if match_hashes:
                                    for p in range(i, i + 1 + hashes):
                                        if out[p] != "\n":
                                            out[p] = " "
                                    i += 1 + hashes
                                    break
                            if out[i] != "\n":
                                out[i] = " "
                            i += 1
                        continue
            # Byte/C string literal: b"..." or c"..."
            if ch in ("b", "c") and i + 1 < n and source[i + 1] == '"':
                prev_ok = i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_")
                if prev_ok:
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    while i < n:
                        if source[i] == "\\" and i + 1 < n:
                            if out[i] != "\n":
                                out[i] = " "
                            if out[i + 1] != "\n":
                                out[i + 1] = " "
                            i += 2
                            continue
                        if source[i] == '"':
                            out[i] = " "
                            i += 1
                            break
                        if out[i] != "\n":
                            out[i] = " "
                        i += 1
                    continue
        # Normal string literal: "..."
        if ch == '"':
            out[i] = " "
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    if out[i] != "\n":
                        out[i] = " "
                    if out[i + 1] != "\n":
                        out[i + 1] = " "
                    i += 2
                    continue
                if source[i] == '"':
                    out[i] = " "
                    i += 1
                    break
                if out[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        # Character literal (distinguish from lifetime 'a): 'x' or '\n' or '\u{...}'
        if ch == "'" and i + 1 < n:
            if source[i + 1] == "\\":
                k = i + 2
                while k < n and source[k] not in ("'", "\n") and (k - i) <= 12:
                    k += 1
                if k < n and source[k] == "'":
                    for p in range(i, k + 1):
                        out[p] = " "
                    i = k + 1
                    continue
            elif i + 2 < n and source[i + 2] == "'" and source[i + 1] != "\n":
                out[i] = " "
                out[i + 1] = " "
                out[i + 2] = " "
                i += 3
                continue
        i += 1
    return "".join(out)


def offset_to_line_col(source: str, offset: int) -> tuple[int, int]:
    line = source.count("\n", 0, offset) + 1
    last_nl = source.rfind("\n", 0, offset)
    col = offset - last_nl
    return line, col


def find_matching_delim(masked: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    n = len(masked)
    for i in range(open_idx, n):
        c = masked[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return n - 1


def find_matching_brace(masked: str, open_idx: int) -> int:
    return find_matching_delim(masked, open_idx, "{", "}")


def find_matching_paren(masked: str, open_idx: int) -> int:
    return find_matching_delim(masked, open_idx, "(", ")")


def find_matching_bracket(masked: str, open_idx: int) -> int:
    return find_matching_delim(masked, open_idx, "[", "]")


def find_fn_body_brace(masked: str, search_start: int, search_end: int | None = None) -> int:
    """Locate the opening `{` of a Rust function body after its name.

    Skips balanced `(...)`, `[...]`, and `<...>` (preserving `->` return arrows)
    so `{ ... }` expressions inside const-generic return types such as
    `async fn f<const N: usize>() -> [u8; { 1 + 1 }] { ... }` are never
    mistaken for the function body opening brace.
    Returns `-1` if the function is a semicolon-terminated declaration or has no body.
    """
    end = len(masked) if search_end is None else min(len(masked), search_end)
    paren_depth = 0
    bracket_depth = 0
    angle_depth = 0
    i = search_start
    while i < end:
        ch = masked[i]
        # Skip `->` return arrow so `>` does not affect angle_depth
        if ch == "-" and i + 1 < end and masked[i + 1] == ">":
            i += 2
            continue
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif ch == "<" and paren_depth == 0 and bracket_depth == 0:
            angle_depth += 1
        elif ch == ">" and paren_depth == 0 and bracket_depth == 0 and angle_depth > 0:
            angle_depth -= 1
        elif paren_depth == 0 and bracket_depth == 0 and angle_depth == 0:
            if ch == "{":
                return i
            if ch == ";":
                return -1
        i += 1
    return -1


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Convert a POSIX glob with proper recursive `**` semantics into a regex.

    `core/src/**/*.rs` matches BOTH `core/src/lib.rs` (zero intermediate
    directories) AND `core/src/a/b/config.rs`.
    """
    pat = pattern.replace("\\", "/")
    i = 0
    n = len(pat)
    out = ["^"]
    while i < n:
        if pat[i : i + 3] == "**/":
            out.append("(?:.*/)?")
            i += 3
        elif pat[i : i + 2] == "**":
            out.append(".*")
            i += 2
        elif pat[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            out.append("[^/]")
            i += 1
        elif pat[i] == "[":
            j = pat.find("]", i + 1)
            if j == -1:
                out.append(re.escape("["))
                i += 1
            else:
                inner = pat[i + 1 : j]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                out.append(f"[{inner}]")
                i = j + 1
        else:
            out.append(re.escape(pat[i]))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def matches_any_glob(rel_path: str, globs: tuple[str, ...]) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    for pat in globs:
        rx = _GLOB_CACHE.get(pat)
        if rx is None:
            rx = glob_to_regex(pat)
            _GLOB_CACHE[pat] = rx
        if rx.match(norm):
            return True
    return False
