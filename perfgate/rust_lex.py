"""Shared Rust lexical masking, delimiter matching, and recursive glob helpers."""

from __future__ import annotations

import re

_GLOB_CACHE: dict[str, re.Pattern[str]] = {}

_NON_NL_RE = re.compile(r"[^\n]+")
_BLOCK_COMMENT_TOKEN_RE = re.compile(r"/\*|\*/")
_LEX_TOKEN_RE = re.compile(
    r"//[^\n]*"
    r"|/\*"
    r"|(?<![A-Za-z0-9_])(?:b|c)?r(#*)\""
    r"|(?:(?<![A-Za-z0-9_])[bc])?\"(?:\\[\s\S]|[^\"\\])*\""
    r"|(?:(?<![A-Za-z0-9_])b)?'(?:\\(?:u\{[0-9A-Fa-f_]{1,6}\}|x[0-9A-Fa-f]{2}|[^\n])|[^'\\\n])'"
)

_DELIM_RE_MAP: dict[tuple[str, str], re.Pattern[str]] = {
    ("{", "}"): re.compile(r"[{}]"),
    ("(", ")"): re.compile(r"[()]"),
    ("[", "]"): re.compile(r"[\[\]]"),
}


def _mask_preserving_newlines(chunk: str) -> str:
    if "\n" not in chunk:
        return " " * len(chunk)
    return _NON_NL_RE.sub(lambda m: " " * (m.end() - m.start()), chunk)


def mask_rust_comments_and_strings(source: str) -> str:
    """Replace comments and string/raw-string/char literal contents with spaces.

    Preserves exact string length and all newline (`\\n`) positions so line/column
    offsets match the original source 1-to-1.
    """
    n = len(source)
    out: list[str] = []
    pos = 0

    while pos < n:
        m = _LEX_TOKEN_RE.search(source, pos)
        if m is None:
            if pos == 0:
                return source
            out.append(source[pos:])
            break

        start = m.start()
        end = m.end()
        tok = m.group(0)

        if start > pos:
            out.append(source[pos:start])

        if tok == "/*":
            # Nested Rust block comment
            depth = 1
            scan = end
            while scan < n and depth > 0:
                bm = _BLOCK_COMMENT_TOKEN_RE.search(source, scan)
                if bm is None:
                    scan = n
                    break
                if bm.group(0) == "/*":
                    depth += 1
                else:
                    depth -= 1
                scan = bm.end()
            out.append(_mask_preserving_newlines(source[start:scan]))
            pos = scan
            continue

        hashes = m.group(1)
        if hashes is not None:
            # Raw string literal: r"...", r#"..."#, br#"..."#, cr#"..."#
            closer = '"' + hashes
            close_idx = source.find(closer, end)
            scan = (close_idx + len(closer)) if close_idx != -1 else n
            out.append(_mask_preserving_newlines(source[start:scan]))
            pos = scan
            continue

        # Line comment, normal/byte/c string literal, or char literal
        out.append(_mask_preserving_newlines(tok))
        pos = end

    return "".join(out)


def offset_to_line_col(source: str, offset: int) -> tuple[int, int]:
    line = source.count("\n", 0, offset) + 1
    last_nl = source.rfind("\n", 0, offset)
    col = offset - last_nl
    return line, col


def find_matching_delim(masked: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    rx = _DELIM_RE_MAP.get((open_ch, close_ch))
    if rx is not None:
        depth = 0
        for m in rx.finditer(masked, open_idx):
            if m.group(0) == open_ch:
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    return m.start()
        return len(masked) - 1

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
        elif ch == "{" and paren_depth == 0 and bracket_depth == 0 and angle_depth > 0:
            # Skip const-generic block expressions like `Foo<{ N < 4 }>` so `<`/`>` inside do not corrupt angle_depth
            close_brace = find_matching_brace(masked, i)
            i = close_brace + 1
            continue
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
    norm = rel_path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    norm = norm.lstrip("/")
    for pat in globs:
        rx = _GLOB_CACHE.get(pat)
        if rx is None:
            rx = glob_to_regex(pat)
            _GLOB_CACHE[pat] = rx
        if rx.match(norm):
            return True
    return False
