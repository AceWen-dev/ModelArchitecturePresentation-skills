#!/usr/bin/env python3
"""
trace_pytorch.py — Dual-mode PyTorch Architecture & Tensor Shape Tracer.

Modes:
1. Static AST Analysis (always runs, zero dependencies):
   Extracts nn.Module classes, __init__ submodules/hyperparameters, and
   step-by-step forward() tensor operations (projections, reshapes,
   activations, matrix products, residual merges) with exact line numbers.

2. Dynamic Forward Hook Shape Tracing (optional, requires `torch`):
   Instantiates a target nn.Module with distinct dummy dimensions, runs a
   no_grad forward pass on CPU, records exact input/output shapes, parameter
   counts, and trainable/frozen flags for every submodule, and maps concrete
   dimensions back to symbolic notation (e.g., [2, 11, 64] -> [B, L, D]).

Usage examples:
  # Static AST analysis only:
  python3 trace_pytorch.py path/to/model.py

  # Static AST + Dynamic shape tracing with symbolic mapping:
  python3 trace_pytorch.py path/to/model.py \
    --class-name TransformerModel \
    --init-kwargs '{"vocab_size": 1000, "dim": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2}' \
    --inputs 'int:[2,11]:1000' \
    --symbols '{"2":"B", "11":"L", "64":"D", "4":"H", "2_kv":"H_kv", "16":"d_k", "1000":"V"}'
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SHAPE_OPS = {
    "view", "reshape", "transpose", "permute", "contiguous", "flatten",
    "unflatten", "unsqueeze", "squeeze", "expand", "repeat", "repeat_interleave",
    "chunk", "split", "unbind", "cat", "stack", "rearrange", "reduce",
    "einsum", "matmul", "bmm", "mm", "masked_fill", "triu", "tril",
}

MATH_FUNCS = {
    "softmax", "log_softmax", "silu", "gelu", "relu", "sigmoid", "tanh",
    "softplus", "exp", "cos", "sin", "rsqrt", "sqrt", "mean", "sum", "norm",
    "layer_norm", "rms_norm", "scaled_dot_product_attention", "conv1d", "conv2d",
    "linear", "embedding", "dropout", "cumsum",
}


def _unparse(node: Optional[ast.AST]) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return "<expr>"


def _extract_called_ops(node: ast.AST) -> Tuple[List[str], List[str]]:
    shape_ops: List[str] = []
    math_ops: List[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func_name = ""
            if isinstance(sub.func, ast.Name):
                func_name = sub.func.id
            elif isinstance(sub.func, ast.Attribute):
                func_name = sub.func.attr
            if func_name in SHAPE_OPS and func_name not in shape_ops:
                shape_ops.append(func_name)
            if func_name in MATH_FUNCS and func_name not in math_ops:
                math_ops.append(func_name)
        elif isinstance(sub, ast.BinOp):
            op_map = {
                ast.Add: "+",
                ast.Sub: "-",
                ast.Mult: "*",
                ast.MatMult: "@",
                ast.Div: "/",
            }
            sym = op_map.get(type(sub.op))
            if sym and sym not in math_ops:
                math_ops.append(sym)
    return shape_ops, math_ops


def _is_nn_module_base(base: ast.AST) -> bool:
    txt = _unparse(base)
    return any(
        key in txt
        for key in ("Module", "PreTrainedModel", "Model", "Block", "Layer")
    )


def analyze_ast(file_path: Path) -> Dict[str, Any]:
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))

    modules_info: List[Dict[str, Any]] = []
    helper_functions: List[Dict[str, Any]] = []

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            args = [a.arg for a in node.args.args]
            s_ops, m_ops = _extract_called_ops(node)
            helper_functions.append({
                "name": node.name,
                "lines": [node.lineno, getattr(node, "end_lineno", node.lineno)],
                "args": args,
                "docstring": ast.get_docstring(node) or "",
                "shape_ops": s_ops,
                "math_ops": m_ops,
            })

        elif isinstance(node, ast.ClassDef):
            bases = [_unparse(b) for b in node.bases]
            if not any(_is_nn_module_base(b) for b in node.bases):
                continue

            submodules: List[Dict[str, Any]] = []
            hyperparams: List[Dict[str, Any]] = []
            methods: Dict[str, Any] = {}

            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    if item.name == "__init__":
                        for stmt in ast.walk(item):
                            if isinstance(stmt, ast.Assign) and stmt.targets:
                                target = _unparse(stmt.targets[0])
                                val = _unparse(stmt.value)
                                if target.startswith("self."):
                                    attr = target[5:]
                                    if isinstance(stmt.value, ast.Call):
                                        submodules.append({
                                            "attr": attr,
                                            "expr": val,
                                            "line": stmt.lineno,
                                        })
                                    else:
                                        hyperparams.append({
                                            "attr": attr,
                                            "expr": val,
                                            "line": stmt.lineno,
                                        })
                            elif isinstance(stmt, ast.Call) and "register_buffer" in _unparse(stmt.func):
                                submodules.append({
                                    "attr": f"buffer({_unparse(stmt.args[0]) if stmt.args else '?'})",
                                    "expr": _unparse(stmt),
                                    "line": stmt.lineno,
                                })
                    else:
                        args = [a.arg for a in item.args.args if a.arg != "self"]
                        steps: List[Dict[str, Any]] = []
                        for stmt in item.body:
                            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                                continue  # skip docstring
                            s_ops, m_ops = _extract_called_ops(stmt)
                            steps.append({
                                "lines": [stmt.lineno, getattr(stmt, "end_lineno", stmt.lineno)],
                                "code": _unparse(stmt),
                                "shape_ops": s_ops,
                                "math_ops": m_ops,
                            })
                        methods[item.name] = {
                            "lines": [item.lineno, getattr(item, "end_lineno", item.lineno)],
                            "args": args,
                            "docstring": ast.get_docstring(item) or "",
                            "steps": steps,
                        }

            modules_info.append({
                "class_name": node.name,
                "bases": bases,
                "lines": [node.lineno, getattr(node, "end_lineno", node.lineno)],
                "docstring": ast.get_docstring(node) or "",
                "hyperparams": hyperparams,
                "submodules": submodules,
                "methods": methods,
            })

    return {
        "file": str(file_path.resolve()),
        "modules": modules_info,
        "helper_functions": helper_functions,
    }


def _parse_input_spec(spec: str, torch_mod: Any) -> Any:
    """
    Parse dummy input specifications:
      - 'float:[2,11,64]' or '[2,11,64]' -> torch.randn(2, 11, 64)
      - 'int:[2,11]:1000' -> torch.randint(0, 1000, (2, 11))
      - 'bool:[2,11]' -> torch.ones(2, 11, dtype=torch.bool)
    Multiple arguments separated by ';', e.g. 'int:[2,11]:1000;bool:[2,11]'
    """
    tensors = []
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        if part.startswith("["):
            shape = json.loads(part)
            tensors.append(torch_mod.randn(*shape))
        elif part.startswith("float:"):
            shape = json.loads(part.split(":", 1)[1])
            tensors.append(torch_mod.randn(*shape))
        elif part.startswith("int:"):
            _, shape_str, *rest = part.split(":")
            shape = json.loads(shape_str)
            high = int(rest[0]) if rest else 100
            tensors.append(torch_mod.randint(0, high, tuple(shape), dtype=torch_mod.long))
        elif part.startswith("bool:"):
            shape = json.loads(part.split(":", 1)[1])
            tensors.append(torch_mod.ones(*shape, dtype=torch_mod.bool))
        else:
            raise ValueError(f"Unrecognized input spec segment: {part}")
    return tensors


def _format_shape(obj: Any, symbol_map: Dict[int, str]) -> Any:
    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        dims = list(obj.shape)
        sym_dims = [symbol_map.get(d, str(d)) for d in dims]
        dtype_str = str(obj.dtype).replace("torch.", "")
        return {
            "numeric": dims,
            "symbolic": f"[{', '.join(sym_dims)}]",
            "dtype": dtype_str,
        }
    if isinstance(obj, (tuple, list)):
        return [_format_shape(x, symbol_map) for x in obj]
    if isinstance(obj, dict):
        return {k: _format_shape(v, symbol_map) for k, v in obj.items()}
    return str(type(obj).__name__)


def trace_dynamic(
    file_path: Path,
    class_name: str,
    init_kwargs: Dict[str, Any],
    input_spec: str,
    symbol_map: Dict[int, str],
) -> Dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {
            "available": False,
            "error": "PyTorch (`torch`) is not installed in the current Python environment; relying on static AST analysis.",
        }

    torch.manual_seed(0)
    sys.path.insert(0, str(file_path.parent.resolve()))
    spec = importlib.util.spec_from_file_location("_traced_target_mod", str(file_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    if not hasattr(mod, class_name):
        raise ValueError(f"Class '{class_name}' not found in {file_path}")
    cls = getattr(mod, class_name)
    model = cls(**init_kwargs)
    model.eval()

    inputs = _parse_input_spec(input_spec, torch)
    trace_events: List[Dict[str, Any]] = []
    hooks = []

    def make_hook(name: str, submod: Any):
        def _hook(_m: Any, inp: Any, out: Any):
            total_p = sum(p.numel() for p in submod.parameters(recurse=False))
            train_p = sum(p.numel() for p in submod.parameters(recurse=False) if p.requires_grad)
            all_sub_p = sum(p.numel() for p in submod.parameters(recurse=True))
            all_train_p = sum(p.numel() for p in submod.parameters(recurse=True) if p.requires_grad)
            trace_events.append({
                "module_path": name or "<root>",
                "module_type": type(submod).__name__,
                "depth": 0 if not name else name.count(".") + 1,
                "inputs": _format_shape(inp, symbol_map),
                "outputs": _format_shape(out, symbol_map),
                "direct_params": total_p,
                "subtree_params": all_sub_p,
                "trainable": all_train_p > 0 or all_sub_p == 0,
                "frozen_params": all_sub_p - all_train_p,
            })
        return _hook

    for name, submod in model.named_modules():
        hooks.append(submod.register_forward_hook(make_hook(name, submod)))

    with torch.no_grad():
        root_out = model(*inputs)

    for h in hooks:
        h.remove()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "available": True,
        "class_name": class_name,
        "init_kwargs": init_kwargs,
        "symbol_map": {str(k): v for k, v in symbol_map.items()},
        "root_inputs": _format_shape(inputs, symbol_map),
        "root_outputs": _format_shape(root_out, symbol_map),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": total_params - trainable_params,
        "events": trace_events,
    }


def format_markdown_summary(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    ast_info = report["ast"]
    lines.append(f"# PyTorch Trace Summary: `{Path(ast_info['file']).name}`\n")

    lines.append("## 1. Discovered `nn.Module` Classes (AST)")
    for m in ast_info["modules"]:
        lines.append(f"### `{m['class_name']}({', '.join(m['bases'])})` (Lines {m['lines'][0]}–{m['lines'][1]})")
        if m["docstring"]:
            lines.append(f"> {m['docstring'].splitlines()[0]}")
        if m["submodules"]:
            lines.append("- **Submodules / Buffers**:")
            for sub in m["submodules"]:
                lines.append(f"  - `self.{sub['attr']}` = `{sub['expr']}` (L{sub['line']})")
        if "forward" in m["methods"]:
            fwd = m["methods"]["forward"]
            lines.append(f"- **`forward({', '.join(fwd['args'])})` Dataflow** (L{fwd['lines'][0]}–{fwd['lines'][1]}):")
            for st in fwd["steps"]:
                tags = []
                if st["shape_ops"]:
                    tags.append(f"shape:{','.join(st['shape_ops'])}")
                if st["math_ops"]:
                    tags.append(f"math:{','.join(st['math_ops'])}")
                tag_str = f" `[{'; '.join(tags)}]`" if tags else ""
                code_preview = st["code"].replace("\n", " ⏎ ")
                if len(code_preview) > 140:
                    code_preview = code_preview[:137] + "..."
                lines.append(f"  - L{st['lines'][0]}: `{code_preview}`{tag_str}")
        lines.append("")

    dyn = report.get("dynamic")
    if dyn:
        lines.append("## 2. Dynamic Runtime Tensor Shape Trace")
        if not dyn.get("available"):
            lines.append(f"- Dynamic trace skipped: {dyn.get('error')}")
        else:
            lines.append(
                f"- **Root Module**: `{dyn['class_name']}` | "
                f"**Total Params**: `{dyn['total_params']:,}` "
                f"(Trainable: `{dyn['trainable_params']:,}`, Frozen: `{dyn['frozen_params']:,}`)"
            )
            lines.append(f"- **Symbol Mapping**: `{json.dumps(dyn['symbol_map'])}`")
            lines.append("\n| Depth | Module Path | Type | Input Shape(s) | Output Shape(s) | Subtree Params |")
            lines.append("| :---: | :--- | :--- | :--- | :--- | ---: |")
            for ev in dyn["events"]:
                inp = ev["inputs"]
                if isinstance(inp, list):
                    inp_s = ", ".join(x.get("symbolic", str(x)) if isinstance(x, dict) else str(x) for x in inp)
                elif isinstance(inp, dict):
                    inp_s = inp.get("symbolic", str(inp))
                else:
                    inp_s = str(inp)
                out = ev["outputs"]
                if isinstance(out, dict) and "symbolic" in out:
                    out_s = f"{out['symbolic']} ({out['dtype']})"
                elif isinstance(out, list):
                    out_s = ", ".join(x.get("symbolic", str(x)) if isinstance(x, dict) else str(x) for x in out)
                else:
                    out_s = str(out)
                lines.append(
                    f"| {ev['depth']} | `{ev['module_path']}` | `{ev['module_type']}` | "
                    f"`{inp_s}` | `{out_s}` | {ev['subtree_params']:,} |"
                )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="PyTorch AST & Dynamic Shape Tracer")
    parser.add_argument("file", type=Path, help="Path to PyTorch .py source file")
    parser.add_argument("--class-name", type=str, default=None, help="Target nn.Module class for dynamic tracing")
    parser.add_argument("--init-kwargs", type=str, default="{}", help="JSON dict of __init__ kwargs")
    parser.add_argument("--inputs", type=str, default=None, help="Dummy input spec, e.g. 'int:[2,11]:1000' or 'float:[2,11,64]'")
    parser.add_argument("--symbols", type=str, default="{}", help="JSON dict mapping dummy integer sizes to symbols, e.g. '{\"2\":\"B\",\"11\":\"L\",\"64\":\"D\"}'")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown", help="Output format")
    parser.add_argument("--output", type=Path, default=None, help="Optional output file path")
    args = parser.parse_args()

    if not args.file.exists():
        sys.stderr.write(f"Error: File not found: {args.file}\n")
        sys.exit(1)

    report: Dict[str, Any] = {
        "ast": analyze_ast(args.file),
    }

    if args.class_name and args.inputs:
        init_kwargs = json.loads(args.init_kwargs)
        raw_symbols = json.loads(args.symbols)
        symbol_map: Dict[int, str] = {}
        for k, v in raw_symbols.items():
            try:
                symbol_map[int(k)] = str(v)
            except ValueError:
                pass
        report["dynamic"] = trace_dynamic(
            file_path=args.file,
            class_name=args.class_name,
            init_kwargs=init_kwargs,
            input_spec=args.inputs,
            symbol_map=symbol_map,
        )

    out_text = (
        json.dumps(report, indent=2, ensure_ascii=False)
        if args.format == "json"
        else format_markdown_summary(report)
    )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_text, encoding="utf-8")
        print(f"Wrote trace output to {args.output}")
    else:
        print(out_text)


if __name__ == "__main__":
    main()
