"""Signature-first Rust reader with Tree-sitter AST parsing and brace-counting fallback.

Preserves exact 1-indexed `file:line` coordinates for every item and supports
skeleton views, targeted symbol inspection, line-range slices, and compact JSON output.
Zero repository-specific symbol hardcoding.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Any

from perfgate import __version__
from perfgate.rust_lex import (
    find_fn_body_brace,
    find_matching_brace,
    mask_rust_comments_and_strings,
)

SCHEMA_VERSION = "1.0"

try:
    import tree_sitter
    import tree_sitter_rust

    _HAS_TREE_SITTER = True
except Exception:
    tree_sitter = None  # type: ignore[assignment]
    tree_sitter_rust = None  # type: ignore[assignment]
    _HAS_TREE_SITTER = False


@dataclass(frozen=True)
class RustItem:
    kind: str  # fn, struct, enum, trait, impl, mod, const, static, type, macro
    name: str
    signature: str
    file: str
    start_line: int
    end_line: int
    is_async: bool = False
    is_pub: bool = False
    parent: str | None = None
    cfg_attrs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cfg_attrs"] = list(self.cfg_attrs)
        return d


def _make_ts_parser() -> Any:
    lang = tree_sitter.Language(tree_sitter_rust.language())
    return tree_sitter.Parser(lang)


def _node_text(src_bytes: bytes, node: Any) -> str:
    return src_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_signature_from_node(src_bytes: bytes, node: Any) -> str:
    body = node.child_by_field_name("body")
    if body is not None:
        raw = src_bytes[node.start_byte : body.start_byte].decode("utf-8", errors="replace")
    else:
        raw = _node_text(src_bytes, node)
    return " ".join(raw.strip().split())


def _is_cfg_attr_text(attr_text: str) -> bool:
    compact = re.sub(r"\s+", "", attr_text)
    return compact.startswith("#[cfg(") or compact.startswith("#[cfg_attr(")


def _leading_attrs_info(node: Any, src_bytes: bytes) -> tuple[int, tuple[str, ...]]:
    """Walk upward over leading `attribute_item` and comment siblings.

    Skips `line_comment`/`block_comment` siblings (e.g. `///` doc comments) so
    outer `#[cfg(...)]`/`#[derive(...)]` attributes above doc comments are
    preserved in `start_line` and `cfg_attrs`.
    """
    cur = node.prev_named_sibling
    start_row = node.start_point[0]
    cfg_attrs: list[str] = []
    while cur is not None:
        if cur.type == "attribute_item":
            start_row = cur.start_point[0]
            attr_text = " ".join(_node_text(src_bytes, cur).strip().split())
            if _is_cfg_attr_text(attr_text):
                cfg_attrs.append(attr_text)
            cur = cur.prev_named_sibling
        elif cur.type in ("line_comment", "block_comment"):
            cur = cur.prev_named_sibling
        else:
            break
    cfg_attrs.reverse()
    return start_row + 1, tuple(cfg_attrs)


def _start_line_with_attrs(node: Any) -> int:
    """Include leading `attribute_item` siblings (even across doc comments) in `start_line`."""
    cur = node.prev_named_sibling
    start_row = node.start_point[0]
    while cur is not None:
        if cur.type == "attribute_item":
            start_row = cur.start_point[0]
            cur = cur.prev_named_sibling
        elif cur.type in ("line_comment", "block_comment"):
            cur = cur.prev_named_sibling
        else:
            break
    return start_row + 1


def _extract_items_treesitter(source: str, file_label: str) -> list[RustItem]:
    src_bytes = source.encode("utf-8")
    parser = _make_ts_parser()
    tree = parser.parse(src_bytes)
    items: list[RustItem] = []

    def walk(node: Any, parent_name: str | None = None) -> None:
        ntype = node.type
        if ntype in ("function_item", "function_signature_item"):
            name_node = node.child_by_field_name("name")
            name = _node_text(src_bytes, name_node) if name_node else "<anon>"
            sig = _extract_signature_from_node(src_bytes, node)
            start_line, cfg_attrs = _leading_attrs_info(node, src_bytes)
            items.append(
                RustItem(
                    kind="fn",
                    name=name,
                    signature=sig,
                    file=file_label,
                    start_line=start_line,
                    end_line=node.end_point[0] + 1,
                    is_async=bool(re.search(r"\basync\s+fn\b", sig)),
                    is_pub=sig.startswith("pub"),
                    parent=parent_name,
                    cfg_attrs=cfg_attrs,
                )
            )
            return
        if ntype == "macro_definition":
            name_node = node.child_by_field_name("name")
            name = _node_text(src_bytes, name_node) if name_node else "<macro>"
            first_line = _node_text(src_bytes, node).splitlines()[0].strip()
            start_line, cfg_attrs = _leading_attrs_info(node, src_bytes)
            items.append(
                RustItem(
                    kind="macro",
                    name=name,
                    signature=first_line,
                    file=file_label,
                    start_line=start_line,
                    end_line=node.end_point[0] + 1,
                    is_async=False,
                    is_pub=False,
                    parent=parent_name,
                    cfg_attrs=cfg_attrs,
                )
            )
            return
        if ntype in ("struct_item", "enum_item", "trait_item", "mod_item", "type_item", "const_item", "static_item"):
            kind = ntype.replace("_item", "")
            name_node = node.child_by_field_name("name")
            name = _node_text(src_bytes, name_node) if name_node else "<anon>"
            sig = _extract_signature_from_node(src_bytes, node)
            start_line, cfg_attrs = _leading_attrs_info(node, src_bytes)
            items.append(
                RustItem(
                    kind=kind,
                    name=name,
                    signature=sig,
                    file=file_label,
                    start_line=start_line,
                    end_line=node.end_point[0] + 1,
                    is_async=False,
                    is_pub=sig.startswith("pub"),
                    parent=parent_name,
                    cfg_attrs=cfg_attrs,
                )
            )
            if ntype in ("trait_item", "mod_item"):
                body = node.child_by_field_name("body")
                if body is not None:
                    for ch in body.children:
                        walk(ch, parent_name=name)
            return
        if ntype == "impl_item":
            type_node = node.child_by_field_name("type")
            trait_node = node.child_by_field_name("trait")
            type_name = _node_text(src_bytes, type_node) if type_node else "<impl>"
            if trait_node is not None:
                impl_label = f"{_node_text(src_bytes, trait_node)} for {type_name}"
            else:
                impl_label = type_name
            sig = _extract_signature_from_node(src_bytes, node)
            start_line, cfg_attrs = _leading_attrs_info(node, src_bytes)
            items.append(
                RustItem(
                    kind="impl",
                    name=impl_label,
                    signature=sig,
                    file=file_label,
                    start_line=start_line,
                    end_line=node.end_point[0] + 1,
                    is_async=False,
                    is_pub=False,
                    parent=parent_name,
                    cfg_attrs=cfg_attrs,
                )
            )
            body = node.child_by_field_name("body")
            if body is not None:
                for ch in body.children:
                    walk(ch, parent_name=impl_label)
            return
        for ch in node.children:
            walk(ch, parent_name=parent_name)

    walk(tree.root_node)
    return items


# Support `pub(...)`, `default`, `const`, `async`, `unsafe`, `extern "..."` in any valid Rust order, plus `macro_rules!`.
_FALLBACK_ITEM_RE = re.compile(
    r"^[ \t]*(?P<pub>pub(?:\s*\([^)]*\))?\s+)?"
    r"(?P<quals>(?:(?:default|const|async|unsafe|extern(?:\s+\"[^\"]*\")?)\s+)*)"
    r"(?P<kind>(?:fn|struct|enum|trait|impl|mod|const|static|type)\b|macro_rules!(?=\s))"
    r"(?P<rest>[^\n]*)",
    re.MULTILINE,
)


def _find_top_level_semi(masked: str, search_start: int) -> int:
    """Locate the first `;` at depth 0 of `()`, `[]`, `<>`, `{}` (ignoring `[T; N]`)."""
    paren_depth = 0
    bracket_depth = 0
    angle_depth = 0
    brace_depth = 0
    n = len(masked)
    i = search_start
    while i < n:
        ch = masked[i]
        if ch == "-" and i + 1 < n and masked[i + 1] == ">":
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
        elif ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        elif ch == "<" and paren_depth == 0 and bracket_depth == 0 and brace_depth == 0:
            angle_depth += 1
        elif ch == ">" and paren_depth == 0 and bracket_depth == 0 and brace_depth == 0 and angle_depth > 0:
            angle_depth -= 1
        elif ch == ";" and paren_depth == 0 and bracket_depth == 0 and angle_depth == 0 and brace_depth == 0:
            return i
        i += 1
    return -1


def _extract_items_brace_fallback(source: str, file_label: str) -> list[RustItem]:
    masked = mask_rust_comments_and_strings(source)
    lines = source.splitlines()
    items: list[RustItem] = []

    for m in _FALLBACK_ITEM_RE.finditer(masked):
        start_off = m.start()
        decl_line = source.count("\n", 0, start_off) + 1
        # Walk upward over outer `#[...]` attribute lines (skipping `///`/`//` comment lines)
        start_line = decl_line
        cfg_attrs: list[str] = []
        probe = decl_line - 2  # 0-based index of line immediately above decl_line
        while probe >= 0:
            stripped_prev = lines[probe].strip()
            if stripped_prev.startswith("#[") and not stripped_prev.startswith("#!["):
                start_line = probe + 1
                if _is_cfg_attr_text(stripped_prev):
                    cfg_attrs.append(" ".join(stripped_prev.split()))
                probe -= 1
            elif stripped_prev.startswith("//"):
                probe -= 1
            else:
                break
        cfg_attrs.reverse()

        raw_kind = m.group("kind")
        kind = "macro" if raw_kind == "macro_rules!" else raw_kind
        quals = m.group("quals") or ""
        is_pub = bool(m.group("pub"))
        is_async = bool(re.search(r"\basync\b", quals))
        orig_line = lines[decl_line - 1].strip() if decl_line <= len(lines) else ""

        rest = m.group("rest").strip()
        if kind == "impl":
            name = rest.split("{", 1)[0].strip() or "<impl>"
        else:
            nm = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", rest)
            name = nm.group(1) if nm else "<anon>"

        brace_pos = find_fn_body_brace(masked, m.start())
        semi_pos = _find_top_level_semi(masked, m.start())
        if brace_pos != -1 and (semi_pos == -1 or brace_pos < semi_pos):
            end_off = find_matching_brace(masked, brace_pos)
            end_line = source.count("\n", 0, end_off) + 1
            sig = " ".join(source[m.start() : brace_pos].strip().split())
        elif semi_pos != -1:
            end_line = source.count("\n", 0, semi_pos) + 1
            sig = " ".join(source[m.start() : semi_pos + 1].strip().split())
        else:
            end_line = start_line
            sig = orig_line

        items.append(
            RustItem(
                kind=kind,
                name=name,
                signature=sig,
                file=file_label,
                start_line=start_line,
                end_line=end_line,
                is_async=is_async,
                is_pub=is_pub,
                parent=None,
                cfg_attrs=tuple(cfg_attrs),
            )
        )
    return items


def parse_rust_items(
    source: str,
    file_label: str = "<memory>",
    force_fallback: bool = False,
) -> tuple[str, list[RustItem]]:
    """Parse Rust items using tree-sitter-rust when available, else brace fallback."""
    if _HAS_TREE_SITTER and not force_fallback:
        return "tree_sitter_rust", _extract_items_treesitter(source, file_label)
    return "brace_fallback", _extract_items_brace_fallback(source, file_label)


def read_rust_file(
    file_path: str | Path,
    symbol: str | None = None,
    line_range: tuple[int, int] | None = None,
    force_fallback: bool = False,
    include_skeleton: bool = False,
) -> dict[str, Any]:
    """Read a Rust file signature-first, optionally extracting a symbol or line slice.

    When `symbol` or `line_range` is requested, omits the full `items` skeleton
    from JSON output unless `include_skeleton=True` to avoid payload bloat.
    Uses compact `L<ln>: ` line prefixes (storing `file` once at top level).
    """
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Rust source file not found: {file_path}")
    source = path.read_text(encoding="utf-8", errors="replace")
    lines = source.splitlines()
    parser_used, items = parse_rust_items(source, str(path), force_fallback=force_fallback)

    focused = symbol is not None or line_range is not None
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": "perfgate-read-rust",
        "version": __version__,
        "file": str(path),
        "total_lines": len(lines),
        "total_items": len(items),
        "parser": parser_used,
    }
    if not focused or include_skeleton:
        result["items"] = [it.to_dict() for it in items]

    if symbol is not None:
        matched = [
            it
            for it in items
            if it.name == symbol
            or (it.parent and f"{it.parent}::{it.name}" == symbol)
            or symbol in it.name
        ]
        exact = [it for it in matched if it.name == symbol or (it.parent and f"{it.parent}::{it.name}" == symbol)]
        chosen = exact if exact else matched
        excerpts = []
        for it in chosen:
            body_lines = [
                f"L{ln}: {lines[ln - 1]}"
                for ln in range(max(1, it.start_line), min(len(lines), it.end_line) + 1)
            ]
            excerpts.append(
                {
                    "item": it.to_dict(),
                    "code": "\n".join(body_lines),
                }
            )
        result["symbol_query"] = symbol
        result["symbol_matches"] = excerpts

    if line_range is not None:
        s_ln, e_ln = line_range
        if s_ln > e_ln:
            raise ValueError(f"Invalid line range {s_ln}:{e_ln}: START must be <= END")
        s_ln = max(1, s_ln)
        e_ln = min(len(lines), e_ln)
        result["line_slice"] = {
            "start_line": s_ln,
            "end_line": e_ln,
            "code": "\n".join(f"L{ln}: {lines[ln - 1]}" for ln in range(s_ln, e_ln + 1)),
        }

    return result


def format_human(result: dict[str, Any]) -> str:
    total_items = result.get("total_items", len(result.get("items", [])))
    out = [
        f"{result['file']} ({result['total_lines']} lines, parser={result['parser']}, {total_items} items)"
    ]
    if "symbol_matches" in result:
        if not result["symbol_matches"]:
            out.append(f"  No symbol matching `{result['symbol_query']}` found.")
        for m in result["symbol_matches"]:
            it = m["item"]
            out.append(f"  -- L{it['start_line']}-L{it['end_line']} [{it['kind']}] {it['name']} --")
            for raw_ln in m["code"].splitlines():
                prefix = f"{result['file']}:"
                if raw_ln.startswith(prefix):
                    out.append(f"  L{raw_ln[len(prefix):]}")
                else:
                    out.append(f"  {raw_ln}")
        return "\n".join(out)
    if "line_slice" in result:
        for raw_ln in result["line_slice"]["code"].splitlines():
            prefix = f"{result['file']}:"
            if raw_ln.startswith(prefix):
                out.append(f"  L{raw_ln[len(prefix):]}")
            else:
                out.append(f"  {raw_ln}")
        return "\n".join(out)
    for it in result.get("items", []):
        prefix = f"{it['parent']}::" if it.get("parent") else ""
        cfg_list = it.get("cfg_attrs") or []
        cfg_prefix = (" ".join(cfg_list) + " ") if cfg_list else ""
        out.append(
            f"  L{it['start_line']}-L{it['end_line']} [{it['kind']}] {prefix}{it['name']} — {cfg_prefix}{it['signature']}"
        )
    return "\n".join(out)
