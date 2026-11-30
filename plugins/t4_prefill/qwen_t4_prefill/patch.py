"""Hash-pinned, single-statement patch of upstream ``unified_attention``.

Mechanism (no site-packages edits, no copied module):

1. Read the source file of the *already imported* upstream module and check its
   sha256 against ``PINNED_SHA256`` (vLLM v0.34.0
   ``vllm/v1/attention/ops/triton_unified_attention.py``).
2. Parse it with ``ast``, take the top-level ``unified_attention`` FunctionDef and
   recompile it unmodified; its bytecode must equal the loaded function's, which
   proves the in-memory function was built from exactly this source.
3. Insert one assignment statement right after the RDNA launch-tuning ``if``
   (i.e. after vLLM's 2D/3D choice, before the grid is built). It calls a hook
   that returns ``(BLOCK_M, BLOCK_Q, TILE_SIZE_PREFILL, launch_num_warps,
   launch_num_stages, total_num_q_blocks)`` - unchanged unless the SM75 guards in
   ``policy.py`` pass. Every node keeps upstream line numbers and filename.
4. Build a new function object over the upstream module's own globals dict (so
   kernels, helpers and module flags stay live and shared) with the original
   defaults, and rebind every module-level reference to the original function in
   ``sys.modules`` (``triton_attn``, ``segmented_attention``, ...). Modules that
   import it later get the patched attribute from the upstream module.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import logging
import sys
import types

from . import policy

logger = logging.getLogger("vllm.qwen_t4_prefill")

MODULE = "vllm.v1.attention.ops.triton_unified_attention"
FUNCTION = "unified_attention"
PINNED_SHA256 = "4f376e7a028866d3bff3c28839d0f9ea2e09257d1bfb2e0e666e2fd623bc2ff7"
ANCHOR_TEST = "(is_gfx1201 or is_gfx1100) and not is_batch_invariant"
LAUNCH_VALUES = (
    "BLOCK_M",
    "BLOCK_Q",
    "TILE_SIZE_PREFILL",
    "launch_num_warps",
    "launch_num_stages",
    "total_num_q_blocks",
)
# hook keyword -> expression evaluated inside upstream unified_attention
GUARDS = {
    "use_3d": "use_3d",
    "q": "q",
    "k": "k",
    "v": "v",
    "kv_quant_mode": "kv_quant_mode",
    "kv_quant_none": "KVQuantMode.NONE",
    "max_seqlen_q": "max_seqlen_q",
    "num_seqs": "num_seqs",
    "num_queries_per_kv": "num_queries_per_kv",
    "head_size": "head_size",
    "head_size_padded": "head_size_padded",
    "sliding_window_val": "sliding_window_val",
    "chunk_lookback": "chunk_lookback",
    "use_td": "use_td",
    "use_alibi_slopes": "use_alibi_slopes",
    "use_qq_bias": "use_qq_bias",
    "sinks": "sinks",
    "softcap": "softcap",
    "use_causal": "use_causal",
    "use_per_seq_causal": "use_per_seq_causal",
    "use_mm_prefix": "use_mm_prefix",
    "use_rswa": "use_rswa",
    "output_scale": "output_scale",
    "q_descale": "q_descale",
    "tuned_large_head": "tuned_large_head",
    "rdna_prefill_tile": "rdna_prefill_tile",
    "is_batch_invariant": "is_batch_invariant",
    "is_rdna": "(is_gfx1201 or is_gfx1100)",
}
MODULE_GLOBALS = ("KVQuantMode", "is_batch_invariant", "is_gfx1201", "is_gfx1100")
MARKER = "_qwen_t4_prefill"


class PatchError(RuntimeError):
    pass


def hook_name(tag: str) -> str:
    return f"_qwen_t4_prefill_launch_{tag}"


def _snippet(tag: str) -> str:
    values = ", ".join(LAUNCH_VALUES)
    kwargs = ", ".join(f"{k}={e}" for k, e in GUARDS.items())
    return f"({values}) = {hook_name(tag)}(({values}), {kwargs})"


def _stored_names(nodes) -> set[str]:
    names: set[str] = set()
    for node in nodes:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                names.add(sub.id)
    return names


def _function_code(fdef: ast.FunctionDef, filename: str) -> types.CodeType:
    module = ast.Module(body=[fdef], type_ignores=[])
    code = compile(module, filename, "exec", dont_inherit=True)
    found = [
        c for c in code.co_consts if isinstance(c, types.CodeType) and c.co_name == fdef.name
    ]
    if len(found) != 1:
        raise PatchError("could not extract compiled function code")
    return found[0]


def transform_source(source: str, filename: str, tag: str):
    """Return (stock_code, patched_code, anchor_line) for ``unified_attention``.

    Pure Python; usable without vLLM/torch for offline checks.
    """
    tree = ast.parse(source, filename)
    fdefs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == FUNCTION]
    if len(fdefs) != 1:
        raise PatchError(f"expected one top-level {FUNCTION}, found {len(fdefs)}")
    fdef = fdefs[0]
    if fdef.decorator_list:
        raise PatchError(f"{FUNCTION} is decorated; refusing to rebuild it")
    stock_code = _function_code(fdef, filename)

    anchor_test = ast.dump(ast.parse(ANCHOR_TEST, mode="eval").body)
    anchors = [
        i
        for i, stmt in enumerate(fdef.body)
        if isinstance(stmt, ast.If) and ast.dump(stmt.test) == anchor_test
    ]
    if len(anchors) != 1:
        raise PatchError(f"anchor `if {ANCHOR_TEST}:` found {len(anchors)} times")
    at = anchors[0] + 1

    arg_names = {a.arg for a in fdef.args.args + fdef.args.kwonlyargs}
    before = arg_names | _stored_names(fdef.body[:at])
    stmt = ast.parse(_snippet(tag)).body[0]
    loaded = {
        n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    missing = loaded - before - set(MODULE_GLOBALS) - {hook_name(tag)}
    if missing:
        raise PatchError(f"upstream locals changed, missing: {sorted(missing)}")
    after_loads = {
        n.id
        for s in fdef.body[at:]
        for n in ast.walk(s)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    unused = set(LAUNCH_VALUES) - after_loads
    if unused:
        raise PatchError(f"launch values no longer read after anchor: {sorted(unused)}")

    line = fdef.body[anchors[0]].end_lineno
    for node in ast.walk(stmt):
        if "lineno" in node._attributes:
            node.lineno = node.end_lineno = line
            node.col_offset = node.end_col_offset = 0
    fdef.body.insert(at, stmt)
    patched_code = _function_code(fdef, filename)
    return stock_code, patched_code, line


def _verified_source(mod) -> tuple[str, str]:
    filename = getattr(mod, "__file__", None)
    if not filename or not filename.endswith(".py"):
        raise PatchError(f"{MODULE} has no .py source ({filename!r})")
    with open(filename, "rb") as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != PINNED_SHA256:
        raise PatchError(f"{filename} sha256 {digest} != pinned {PINNED_SHA256}")
    return raw.decode("utf-8"), filename


def _original(mod):
    fn = mod.__dict__.get(FUNCTION)
    while getattr(fn, MARKER, False):
        fn = fn.__wrapped__
    if not isinstance(fn, types.FunctionType):
        raise PatchError(f"{MODULE}.{FUNCTION} is not a plain function: {fn!r}")
    if fn.__module__ != MODULE or fn.__closure__ is not None:
        raise PatchError(f"{MODULE}.{FUNCTION} was already replaced by {fn.__module__}")
    return fn


def build_variant(config=policy.TUNED_2D, tag: str = "plugin", mod=None):
    """Return a patched copy of upstream ``unified_attention`` (not installed).

    ``config=None`` builds a pass-through copy (patch-mechanism control).
    """
    mod = mod or importlib.import_module(MODULE)
    orig = _original(mod)
    source, filename = _verified_source(mod)
    stock_code, patched_code, line = transform_source(source, filename, tag)
    oc = orig.__code__
    if (stock_code.co_code, stock_code.co_names, stock_code.co_varnames) != (
        oc.co_code,
        oc.co_names,
        oc.co_varnames,
    ) or stock_code.co_firstlineno != oc.co_firstlineno:
        raise PatchError("loaded bytecode does not match the pinned source")
    missing = [g for g in MODULE_GLOBALS if g not in mod.__dict__]
    if missing:
        raise PatchError(f"module globals missing: {missing}")
    if patched_code.co_varnames[: oc.co_argcount] != oc.co_varnames[: oc.co_argcount]:
        raise PatchError("signature changed")

    mod.__dict__[hook_name(tag)] = policy.make_hook(config)
    fn = types.FunctionType(patched_code, mod.__dict__, FUNCTION, orig.__defaults__, None)
    fn.__kwdefaults__ = orig.__kwdefaults__
    fn.__qualname__ = orig.__qualname__
    fn.__doc__ = orig.__doc__
    fn.__annotations__ = dict(orig.__annotations__)
    fn.__wrapped__ = orig
    setattr(fn, MARKER, True)
    fn._qwen_t4_prefill_config = config
    fn._qwen_t4_prefill_line = line
    return fn


def install(config=policy.TUNED_2D) -> dict:
    """Patch ``unified_attention`` process-wide; idempotent. Raises PatchError."""
    mod = importlib.import_module(MODULE)
    current = mod.__dict__.get(FUNCTION)
    if getattr(current, MARKER, False):
        return {"already_installed": True, "rebound": []}
    orig = _original(mod)
    new = build_variant(config, "plugin", mod)
    rebound = []
    for name, m in list(sys.modules.items()):
        d = getattr(m, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for attr, value in list(d.items()):
            if value is orig:
                d[attr] = new
                rebound.append(f"{name}.{attr}")
    if mod.__dict__.get(FUNCTION) is not new:
        raise PatchError("upstream module attribute was not rebound")
    logger.info(
        "SM75 prefill tile patch installed: config=%s hook at %s:%d, rebound %s",
        config,
        mod.__file__,
        new._qwen_t4_prefill_line,
        rebound,
    )
    return {"already_installed": False, "rebound": rebound}
