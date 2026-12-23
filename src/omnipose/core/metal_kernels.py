"""Omnipose's Triton kernels on Apple GPUs, from the same source.

The kernels in affinity_triton.py, eikonal_triton.py, and graph_triton.py are the only definition of what they compute. On a
Mac there is no Triton, so this module reads their Python source and writes the equivalent Metal shader, which PyTorch
compiles at run time (torch.mps.compile_shader). A kernel changed there changes on both kinds of GPU.

``kernels(module_file, names)`` returns objects that are launched exactly like Triton kernels:
``kernel[(blocks,)](*args, BLOCK=..., CONSTANT=...)``.

What is translated is the style these kernels are written in, one program instance per block of independent pixels:

- a value is a scalar here instead of a block of BLOCK lanes; ``tl.program_id(0)`` and ``tl.arange(0, BLOCK)`` give the
  block and the lane of the current thread;
- helpers are inlined, ``tl.constexpr`` parameters and everything computed from them are folded, ``tl.static_range`` loops
  are unrolled, and an ``if`` must have a condition known at that point. What is left has no control flow, so every
  assignment becomes a new constant;
- ``~`` is a logical not: the kernels use it on conditions only.

Anything else (reductions across lanes, broadcasting) raises NotImplementedError when the kernel is first launched, naming
the line. Arithmetic is IEEE float32 without fused multiply-adds, as the Triton launches ask for."""
from __future__ import annotations

import ast
import contextlib
import functools
import operator

import torch

_HEADER = """#include <metal_stdlib>
#pragma METAL fp math_mode(safe)
#pragma clang fp contract(off)
using namespace metal;
template <class T, class U> inline T ld(device T* p, bool m, U other) { return m ? *p : T(other); }
template <class T, class U> inline void st(device T* p, U v, bool m) { if (m) *p = T(v); }
"""
_CTYPE = {"bool": "bool", "int8": "char", "uint8": "uchar", "int16": "short", "int32": "int", "int64": "long", "float16": "half", "float32": "float"}
_ARRAY = {torch.uint8: "uchar", torch.int8: "char", torch.int16: "short", torch.int32: "int", torch.int64: "long", torch.float16: "half",
          torch.float32: "float"}
_BIN = {ast.Add: (operator.add, "+"), ast.Sub: (operator.sub, "-"), ast.Mult: (operator.mul, "*"), ast.Div: (operator.truediv, "/"),
        ast.FloorDiv: (operator.floordiv, "/"), ast.Mod: (operator.mod, "%"), ast.BitAnd: (operator.and_, "&"), ast.BitOr: (operator.or_, "|"),
        ast.LShift: (operator.lshift, "<<"), ast.RShift: (operator.rshift, ">>"), ast.Pow: (operator.pow, None)}
_CMP = {ast.Eq: (operator.eq, "=="), ast.NotEq: (operator.ne, "!="), ast.Lt: (operator.lt, "<"), ast.LtE: (operator.le, "<="),
        ast.Gt: (operator.gt, ">"), ast.GtE: (operator.ge, ">=")}


class _E(str):
    """A Metal expression (anything else the translator handles is a Python constant)."""


def _lit(v):
    if isinstance(v, _E):
        return v
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return f"({v})" if -2 ** 31 < v < 2 ** 31 else f"({v}L)"
    r = repr(float(v))
    return f"({r}f)"


class _Translator:
    def __init__(self, functions):
        self.functions, self.lines, self.n = functions, [], 0

    def fail(self, node, why):
        raise NotImplementedError(f"cannot translate to Metal, line {getattr(node, 'lineno', '?')}: {why}: {ast.unparse(node)}")

    def name(self, v):
        """Keep an expression in a new constant."""
        if not isinstance(v, _E) or v.isidentifier():
            return v
        self.n += 1
        self.lines.append(f"  const auto v{self.n} = {v};")
        return _E(f"v{self.n}")

    # ---- expressions
    def ev(self, node, env):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.Tuple):
            return tuple(self.ev(e, env) for e in node.elts)
        if isinstance(node, ast.BinOp):
            f, op = _BIN[type(node.op)]
            a, b = self.ev(node.left, env), self.ev(node.right, env)
            if not isinstance(a, _E) and not isinstance(b, _E):
                return f(a, b)
            return self.fail(node, "operator") if op is None else _E(f"({_lit(a)} {op} {_lit(b)})")
        if isinstance(node, ast.UnaryOp):
            a = self.ev(node.operand, env)
            if isinstance(node.op, ast.USub):
                return _E(f"(-{a})") if isinstance(a, _E) else -a
            if isinstance(node.op, ast.Invert):
                return _E(f"(!{a})") if isinstance(a, _E) else self.fail(node, "~ of a constant")
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            f, op = _CMP[type(node.ops[0])]
            a, b = self.ev(node.left, env), self.ev(node.comparators[0], env)
            return _E(f"({_lit(a)} {op} {_lit(b)})") if isinstance(a, _E) or isinstance(b, _E) else f(a, b)
        if isinstance(node, ast.BoolOp):                        # constants only: the kernels use & and | on pixels
            v = [self.ev(e, env) for e in node.values]
            if not any(isinstance(e, _E) for e in v):
                return all(v) if isinstance(node.op, ast.And) else any(v)
        if isinstance(node, ast.Call):
            return self.call(node, env)
        return self.fail(node, "expression")

    def dtype(self, node):
        if not (isinstance(node, ast.Attribute) and node.attr in _CTYPE):
            self.fail(node, "data type")
        return _CTYPE[node.attr]

    def call(self, node, env):
        f = node.func
        if isinstance(f, ast.Name):                             # a helper: inline it
            fn = self.functions[f.id]
            names = [a.arg for a in fn.args.args]
            given = {k: self.name(self.ev(a, env)) for k, a in zip(names, node.args)}
            given.update({k.arg: self.name(self.ev(k.value, env)) for k in node.keywords})
            return self.body(fn.body, {k: given[k] for k in names})
        kw = {k.arg: k.value for k in node.keywords}
        if f.attr == "to":
            return _E(f"{self.dtype(node.args[0])}({_lit(self.ev(f.value, env))})")
        arg = lambda i, k=None: self.ev(node.args[i] if i < len(node.args) else kw[k], env)
        lit = lambda i, k=None: _lit(arg(i, k))
        op = f.attr
        if op == "program_id":
            return _E("int(tid / BLOCK)")
        if op == "arange":
            return _E("int(tid % BLOCK)")
        if op == "load":
            return _E(f"ld({lit(0)}, {_lit(self.ev(kw['mask'], env)) if 'mask' in kw else 'true'}, {_lit(self.ev(kw['other'], env)) if 'other' in kw else '0'})")
        if op == "store":
            self.lines.append(f"  st({lit(0)}, {lit(1)}, {_lit(self.ev(kw['mask'], env)) if 'mask' in kw else 'true'});")
            return None
        if op == "where":
            c = arg(0)
            return _E(f"({c} ? {lit(1)} : {lit(2)})") if isinstance(c, _E) else arg(1 if c else 2)
        if op in ("minimum", "maximum"):
            a, b = self.name(arg(0)), self.name(arg(1))
            if not isinstance(a, _E) and not isinstance(b, _E):
                return min(a, b) if op == "minimum" else max(a, b)
            return _E(f"({_lit(a)} {'<' if op == 'minimum' else '>'} {_lit(b)} ? {_lit(a)} : {_lit(b)})")
        if op in ("floor", "abs"):
            return _E(f"{op}({lit(0)})")
        if op == "sqrt":
            return _E(f"precise::sqrt({lit(0)})")
        if op == "pow":
            return _E(f"precise::pow({lit(0)}, {lit(1)})")
        if op == "div_rn":
            return _E(f"({lit(0)} / {lit(1)})")
        if op == "zeros":
            return _E(f"{self.dtype(kw['dtype'] if 'dtype' in kw else node.args[1])}(0)")
        if op == "full":
            return _E(f"{self.dtype(kw['dtype'] if 'dtype' in kw else node.args[2])}({lit(1)})")
        if op == "zeros_like":
            return _E(f"decltype({lit(0)})(0)") if isinstance(arg(0), _E) else 0
        if op == "static_assert":
            assert arg(0), ast.unparse(node)
            return None
        return self.fail(node, "call")

    # ---- statements
    def bind(self, target, value, env):
        if isinstance(target, ast.Tuple):
            if not isinstance(value, tuple) or len(value) != len(target.elts):
                self.fail(target, "unpacking")
            for t, v in zip(target.elts, value):
                self.bind(t, v, env)
        else:
            env[target.id] = self.name(value)

    def body(self, stmts, env):
        for s in stmts:
            if isinstance(s, ast.Return):
                v = self.ev(s.value, env)
                return tuple(self.name(e) for e in v) if isinstance(v, tuple) else self.name(v)
            if isinstance(s, ast.Expr):
                if not isinstance(s.value, ast.Constant):       # not a docstring
                    self.ev(s.value, env)
            elif isinstance(s, ast.Assign):
                self.bind(s.targets[0], self.ev(s.value, env), env)
            elif isinstance(s, ast.AnnAssign):
                self.bind(s.target, self.ev(s.value, env), env)
            elif isinstance(s, ast.AugAssign):
                self.bind(s.target, self.ev(ast.copy_location(ast.BinOp(s.target, s.op, s.value), s), env), env)
            elif isinstance(s, ast.For):
                for k in range(*(self.ev(a, env) for a in s.iter.args)):
                    env[s.target.id] = k
                    if self.body(s.body, env) is not None:
                        self.fail(s, "return inside a loop")
            elif isinstance(s, ast.If):
                test = self.ev(s.test, env)
                if isinstance(test, _E):
                    self.fail(s.test, "a condition that differs between pixels")
                out = self.body(s.body if test else s.orelse, env)
                if out is not None:
                    return out
            else:
                self.fail(s, "statement")
        return None


@functools.cache
def _functions(path):
    with open(path) as fh:
        tree = ast.parse(fh.read())
    return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and any(ast.unparse(d) == "triton.jit" for d in n.decorator_list)}


def source(path, name, kinds, constants):
    """The Metal source of kernel ``name``.

    ``kinds``: per run-time argument, the C type of an array, or 'int' / 'float' for a
    number; ``constants``: the values of its tl.constexpr parameters."""
    functions = _functions(path)
    fn = functions[name]
    t = _Translator(functions)
    env, params = {}, []
    kinds = list(kinds)
    for a in fn.args.args:
        if a.arg in constants:
            env[a.arg] = constants[a.arg]
            continue
        kind = kinds.pop(0)
        i = len(params)
        if kind[0] == "number":
            params.append(f"constant {'long' if kind[1] == 'int' else 'float'}& a{i} [[buffer({i})]]")
            env[a.arg] = _E(f"p{i}")
            t.lines.append(f"  const {kind[1]} p{i} = {kind[1]}(a{i});")
        else:
            params.append(f"device {kind[1]}* a{i} [[buffer({i})]]")
            env[a.arg] = _E(f"a{i}")
    t.body(fn.body, env)
    head = _HEADER + f"constant uint BLOCK = {int(constants['BLOCK'])};\n"
    return head + f"kernel void {name}({', '.join(params)}, uint tid [[thread_position_in_grid]]) {{\n" + "\n".join(t.lines) + "\n}\n"


class MetalKernel:
    """One kernel, launched like its Triton counterpart. Compiled once per set of constants and argument types."""

    def __init__(self, path, name):
        self.path, self.name, self.compiled = path, name, {}

    def __getitem__(self, grid):
        return functools.partial(self._launch, grid[0])

    def _launch(self, blocks, *args, num_warps=None, enable_fp_fusion=None, **constants):
        kinds = tuple(("array", _ARRAY[a.dtype]) if isinstance(a, torch.Tensor) else ("number", "float" if isinstance(a, float) else "int") for a in args)
        key = kinds, tuple(sorted(constants.items()))
        fn = self.compiled.get(key)
        if fn is None:
            fn = self.compiled[key] = getattr(torch.mps.compile_shader(source(self.path, self.name, kinds, constants)), self.name)
        fn(*args, threads=(blocks * constants["BLOCK"],))


@functools.cache
def available() -> bool:
    return torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")


@functools.cache
def kernels(path, *names):
    return tuple(MetalKernel(path, n) for n in names)


def on_device(t: torch.Tensor):
    """Triton launches on the current CUDA device and its stream: make that the tensor's. Nothing to do on a Mac."""
    return torch.cuda.device(t.device) if t.is_cuda else contextlib.nullcontext()
