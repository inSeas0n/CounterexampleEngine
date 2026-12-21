"""Math-safe AST sandbox with anti-lookup-table and anti-small-N-overfitting guards.

Implements a strict AST allowlist sandbox for evolved mathematical
structural generator programs ``generate(n, theta) -> ExactWitness | array``:
  1. Strict module import allowlist (math/scientific/solver libs only; zero OS/net/fs).
  2. Forbidden builtins & dunder attribute escape blocker.
  3. Anti-overfitting AST guards:
     - Bans ``> 2`` size-constant ``if n == <int>`` / ``if N == <int>`` branches.
     - Bans literal numeric sequences/arrays with ``> 32`` elements (anti-lookup-table).
  4. Canonical structural AST hashing for exact duplicate rejection.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from typing import Any

EVOLVE_START_MARKER = "# EVOLVE-BLOCK-START"
EVOLVE_END_MARKER = "# EVOLVE-BLOCK-END"

ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "__future__",
        "ce_engine.spec",
        "collections",
        "collections.abc",
        "dataclasses",
        "fractions",
        "functools",
        "itertools",
        "math",
        "networkx",
        "numpy",
        "pysat",
        "random",
        "scipy",
        "torch",
        "typing",
        "z3",
    }
)

FORBIDDEN_IMPORT_PREFIXES: frozenset[str] = frozenset(
    {
        "networkx.readwrite",
        "numpy.ctypeslib",
        "numpy.distutils",
        "numpy.f2py",
        "numpy.lib._datasource",
        "numpy.testing",
        "scipy.io",
        "torch._dynamo",
        "torch._inductor",
        "torch.compiler",
        "torch.distributed",
        "torch.hub",
        "torch.jit",
        "torch.onnx",
        "torch.package",
        "torch.serialization",
        "torch.utils.cpp_extension",
        "z3.z3core",
    }
)

FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "_os",
        "_sys",
        "_urandom",
        "builtins",
        "ctypes",
        "ctypeslib",
        "format",
        "format_map",
        "fromfile",
        "fromhex",
        "genfromtxt",
        "hub",
        "importlib",
        "io",
        "load",
        "loads",
        "loadtxt",
        "memmap",
        "os",
        "parse_smt2_file",
        "pathlib",
        "read_adjlist",
        "read_edgelist",
        "read_gml",
        "read_graphml",
        "read_multiline_adjlist",
        "read_pajek",
        "read_pickle",
        "read_weighted_edgelist",
        "readwrite",
        "save",
        "saves",
        "savetxt",
        "savez",
        "savez_compressed",
        "serialization",
        "shutil",
        "subprocess",
        "sys",
        "tofile",
        "write_adjlist",
        "write_edgelist",
        "write_gml",
        "write_graphml",
        "write_multiline_adjlist",
        "write_pajek",
        "write_pickle",
        "write_weighted_edgelist",
        "z3core",
    }
)

_NUMERIC_TOKEN_RE = re.compile(r"-?\d+(?:\.\d+)?")
_HEX_PAYLOAD_RE = re.compile(r"^[0-9a-fA-F\s,;_:-]+$")

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "__build_class__",
        "__import__",
        "__loader__",
        "__spec__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "memoryview",
        "open",
        "setattr",
        "type",
        "vars",
    }
)

ALLOWED_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__annotations__",
        "__doc__",
        "__name__",
    }
)

FORBIDDEN_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__base__",
        "__bases__",
        "__builtins__",
        "__class__",
        "__closure__",
        "__code__",
        "__delattr__",
        "__dict__",
        "__func__",
        "__getattribute__",
        "__globals__",
        "__import__",
        "__init_subclass__",
        "__loader__",
        "__mro__",
        "__self__",
        "__setattr__",
        "__spec__",
        "__subclasses__",
        "__wrapped__",
    }
)

SIZE_VAR_NAMES: frozenset[str] = frozenset({"n", "N", "order", "num_vertices", "size"})
DEFAULT_MAX_SIZE_BRANCHES: int = 2
DEFAULT_MAX_LITERAL_NUMERIC_LEN: int = 32
DEFAULT_MAX_AST_NODES: int = 1200
DEFAULT_MAX_LOC: int = 350


@dataclass(frozen=True, slots=True)
class SandboxReport:
    """Result of static AST security, allowlist, and anti-overfitting verification."""

    ok: bool
    ast_nodes: int
    loc: int
    ast_hash: str
    size_branch_count: int = 0
    max_literal_numeric_len: int = 0
    violations: tuple[str, ...] = ()


def extract_evolve_block(source: str) -> str:
    """Return code strictly between ``# EVOLVE-BLOCK-START`` and ``# EVOLVE-BLOCK-END``."""
    lines = source.splitlines()
    start_idx: int | None = None
    end_idx: int | None = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped == EVOLVE_START_MARKER:
            if start_idx is not None:
                raise ValueError("Duplicate # EVOLVE-BLOCK-START marker")
            start_idx = idx
        elif stripped == EVOLVE_END_MARKER:
            if start_idx is None:
                raise ValueError("# EVOLVE-BLOCK-END appeared before # EVOLVE-BLOCK-START")
            end_idx = idx
            break
    if start_idx is None or end_idx is None:
        raise ValueError("Missing # EVOLVE-BLOCK-START .. # EVOLVE-BLOCK-END markers")
    return "\n".join(lines[start_idx + 1 : end_idx])


def count_effective_loc(code: str) -> int:
    """Count non-blank, non-comment lines of Python source."""
    return sum(
        1 for line in code.splitlines() if line.strip() and not line.strip().startswith("#")
    )


def compute_canonical_ast_hash(code: str) -> str:
    """Return deterministic 24-hex SHA-256 structural AST hash (ignoring comments & line numbers)."""
    tree = ast.parse(code)
    dumped = ast.dump(tree, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:24]


def _is_import_allowed(module_name: str, allowed: frozenset[str]) -> bool:
    norm = module_name.strip()
    if not norm:
        return False
    for blocked in FORBIDDEN_IMPORT_PREFIXES:
        if norm == blocked or norm.startswith(f"{blocked}."):
            return False
    if norm in allowed:
        return True
    parts = norm.split(".")
    for i in range(len(parts) - 1, 0, -1):
        prefix = ".".join(parts[:i])
        if prefix in allowed:
            return True
    return False


def _collect_docstring_const_ids(tree: ast.AST) -> set[int]:
    """Return object IDs of module/class/function docstring ``ast.Constant`` nodes."""
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", None)
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                doc_ids.add(id(body[0].value))
    return doc_ids


def _count_encoded_lookup_payload(value: bytes | bytearray | str, max_allowed: int) -> int:
    """Detect lookup-table payloads smuggled inside bytes or dense numeric/hex strings."""
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    if len(value) <= max_allowed:
        return 0
    compact = re.sub(r"\s+", "", value)
    if not compact:
        return 0
    if len(compact) >= 2 * max_allowed and _HEX_PAYLOAD_RE.fullmatch(value):
        hex_digits = sum(1 for ch in compact if ch in "0123456789abcdefABCDEF")
        if hex_digits > 2 * max_allowed:
            return hex_digits // 2
    nums = _NUMERIC_TOKEN_RE.findall(value)
    if len(nums) > max_allowed:
        num_chars = sum(len(tok) for tok in nums)
        if num_chars * 2 >= len(compact):
            return len(nums)
    return 0


def _is_int_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return True
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
        and not isinstance(node.operand.value, bool)
    )


def _is_numeric_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex)) and not isinstance(node.value, bool):
        return True
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float, complex))
        and not isinstance(node.operand.value, bool)
    )


def _count_literal_numeric_scalars(node: ast.AST) -> int:
    """Recursively count scalar numeric literals inside a literal list/tuple/set/dict."""
    if _is_numeric_literal(node):
        return 1
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        if not node.elts:
            return 0
        sub = [_count_literal_numeric_scalars(e) for e in node.elts]
        if all(c > 0 for c in sub):
            return sum(sub)
        return 0
    if isinstance(node, ast.Dict):
        if not node.values:
            return 0
        sub = [_count_literal_numeric_scalars(v) for v in node.values]
        if all(c > 0 for c in sub):
            return sum(sub)
        return 0
    return 0


def _count_size_constant_branches(tree: ast.AST) -> int:
    """Count exact size-constant branches like ``if n == 19:`` or ``if N in {14, 19, 26}:``."""
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            left_is_size = isinstance(node.left, ast.Name) and node.left.id in SIZE_VAR_NAMES
            for op, comp in zip(node.ops, node.comparators, strict=True):
                comp_is_size = isinstance(comp, ast.Name) and comp.id in SIZE_VAR_NAMES
                if isinstance(op, (ast.Eq, ast.NotEq)):
                    if (left_is_size and _is_int_literal(comp)) or (
                        comp_is_size and _is_int_literal(node.left)
                    ):
                        count += 1
                elif (
                    isinstance(op, (ast.In, ast.NotIn))
                    and left_is_size
                    and isinstance(comp, (ast.List, ast.Tuple, ast.Set))
                ):
                    int_elts = sum(1 for e in comp.elts if _is_int_literal(e))
                    count += int_elts
        elif isinstance(node, ast.Match):
            subj = node.subject
            if isinstance(subj, ast.Name) and subj.id in SIZE_VAR_NAMES:
                for case in node.cases:
                    if isinstance(case.pattern, ast.MatchValue) and _is_int_literal(
                        case.pattern.value
                    ):
                        count += 1
                    elif isinstance(case.pattern, ast.MatchOr):
                        count += sum(
                            1
                            for p in case.pattern.patterns
                            if isinstance(p, ast.MatchValue) and _is_int_literal(p.value)
                        )
    return count


def validate_generator_source(
    source: str,
    *,
    allowed_imports: frozenset[str] = ALLOWED_IMPORTS,
    max_size_branches: int = DEFAULT_MAX_SIZE_BRANCHES,
    max_literal_numeric_len: int = DEFAULT_MAX_LITERAL_NUMERIC_LEN,
    max_ast_nodes: int = DEFAULT_MAX_AST_NODES,
    max_loc: int = DEFAULT_MAX_LOC,
    require_evolve_block: bool = False,
) -> SandboxReport:
    """Validate evolved generator Python source against security and anti-cheat AST rules."""
    violations: list[str] = []
    if require_evolve_block:
        try:
            _ = extract_evolve_block(source)
        except ValueError as exc:
            violations.append(str(exc))

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return SandboxReport(
            ok=False,
            ast_nodes=0,
            loc=count_effective_loc(source),
            ast_hash="",
            violations=(f"SyntaxError: {exc.msg} (line {exc.lineno})",),
        )

    nodes = list(ast.walk(tree))
    ast_nodes = len(nodes)
    loc = count_effective_loc(source)
    ast_hash = compute_canonical_ast_hash(source)

    if ast_nodes > max_ast_nodes:
        violations.append(f"AST node count {ast_nodes} exceeds limit {max_ast_nodes}")
    if loc > max_loc:
        violations.append(f"Effective LOC {loc} exceeds limit {max_loc}")

    docstring_const_ids = _collect_docstring_const_ids(tree)
    max_lit_len = 0
    for node in nodes:
        # 1. Strict import allowlist
        if isinstance(node, ast.Import):
            violations.extend(
                f"Forbidden import: {alias.name!r}"
                for alias in node.names
                if not _is_import_allowed(alias.name, allowed_imports)
            )
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                violations.append("Relative imports are forbidden in evolved generators")
            mod = node.module or ""
            if not _is_import_allowed(mod, allowed_imports):
                violations.append(f"Forbidden from-import: {mod!r}")
            for alias in node.names:
                if alias.name == "*":
                    violations.append(f"Wildcard import forbidden: from {mod!r} import *")
                elif (
                    alias.name in FORBIDDEN_ATTRS
                    or alias.name in FORBIDDEN_NAMES
                    or alias.name in FORBIDDEN_DUNDER_ATTRS
                    or (mod and not _is_import_allowed(f"{mod}.{alias.name}", allowed_imports))
                ):
                    violations.append(f"Forbidden imported symbol: {mod}.{alias.name!r}")

        # 2. Forbidden builtins, dangerous re-exports, and dunder escapes
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                violations.append(f"Forbidden identifier: {node.id!r}")
            elif (
                node.id.startswith("__")
                and node.id.endswith("__")
                and node.id not in ALLOWED_DUNDER_ATTRS
            ):
                violations.append(f"Forbidden dunder name: {node.id!r}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                violations.append(f"Forbidden attribute: {node.attr!r}")
            elif node.attr in FORBIDDEN_DUNDER_ATTRS or (
                node.attr.startswith("__")
                and node.attr.endswith("__")
                and node.attr not in ALLOWED_DUNDER_ATTRS
            ):
                violations.append(f"Forbidden dunder attribute: {node.attr!r}")

        # 3. Literal numeric / encoded lookup table detector (> max_literal_numeric_len)
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
            lit_count = _count_literal_numeric_scalars(node)
            if lit_count > max_lit_len:
                max_lit_len = lit_count
        elif (
            isinstance(node, ast.Constant)
            and id(node) not in docstring_const_ids
            and isinstance(node.value, (bytes, bytearray, str))
        ):
            encoded_len = _count_encoded_lookup_payload(node.value, max_literal_numeric_len)
            if encoded_len > max_lit_len:
                max_lit_len = encoded_len

    if max_lit_len > max_literal_numeric_len:
        violations.append(
            f"Hardcoded numeric literal container length {max_lit_len} exceeds anti-lookup limit {max_literal_numeric_len}"
        )

    # 4. Size-constant branch anti-overfitting guard (> 2 branches)
    size_branches = _count_size_constant_branches(tree)
    if size_branches > max_size_branches:
        violations.append(
            f"Size-constant branch count {size_branches} exceeds anti-overfitting limit {max_size_branches}"
        )

    # Deduplicate violations preserving order
    unique_violations = tuple(dict.fromkeys(violations))
    return SandboxReport(
        ok=(len(unique_violations) == 0),
        ast_nodes=ast_nodes,
        loc=loc,
        ast_hash=ast_hash,
        size_branch_count=size_branches,
        max_literal_numeric_len=max_lit_len,
        violations=unique_violations,
    )


_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "RuntimeError": RuntimeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError,
}


def _safe_import_hook(
    allowed_imports: frozenset[str],
) -> Any:
    def _guarded_import(
        name: str,
        globals_: Any = None,
        locals_: Any = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if level != 0 or not _is_import_allowed(name, allowed_imports):
            msg = f"Import blocked by AST sandbox: {name!r}"
            raise ImportError(msg)
        return __import__(name, globals_, locals_, fromlist, level)

    return _guarded_import


def load_generator_callable(
    source: str,
    *,
    entry_name: str = "generate",
    allowed_imports: frozenset[str] = ALLOWED_IMPORTS,
    max_size_branches: int = DEFAULT_MAX_SIZE_BRANCHES,
    max_literal_numeric_len: int = DEFAULT_MAX_LITERAL_NUMERIC_LEN,
) -> tuple[Any, SandboxReport]:
    """Validate ``source`` and execute it in a restricted namespace returning ``entry_name``."""
    report = validate_generator_source(
        source,
        allowed_imports=allowed_imports,
        max_size_branches=max_size_branches,
        max_literal_numeric_len=max_literal_numeric_len,
    )
    if not report.ok:
        msg = "Generator rejected by AST sandbox: " + "; ".join(report.violations)
        raise ValueError(msg)

    builtins_ns = dict(_SAFE_BUILTINS)
    builtins_ns["__import__"] = _safe_import_hook(allowed_imports)
    namespace: dict[str, Any] = {"__builtins__": builtins_ns, "__name__": "ce_evolved_generator"}
    code_obj = compile(source, "<ce_evolved_generator>", "exec")
    exec(code_obj, namespace, namespace)
    fn = namespace.get(entry_name)
    if not callable(fn):
        msg = f"Generator source does not define callable {entry_name!r}"
        raise ValueError(msg)
    return fn, report
