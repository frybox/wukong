"""Emit C11 definitions and host declarations for a checked Ruyi module."""

from .nodes import Expr, Function, Module, Stmt, Type


_SCALARS = {'i32': 'int32_t', 'usize': 'size_t', 'bool': 'bool'}


def symbol(module_name: str, function_name: str) -> str:
    return f'ruyi_{len(module_name)}_{module_name}_{function_name}'


def _type_key(t: Type) -> str:
    if isinstance(t, str):
        return t
    return 'slice_' + _type_key(t[1])


def _ctype(t: Type) -> str:
    if isinstance(t, str):
        return _SCALARS[t]
    return 'ruyi_' + _type_key(t)


def _signature(module: Module, fn: Function) -> str:
    params = ', '.join(f'{_ctype(t)} ruyi_v_{name}' for name, t in fn.params)
    return f'{_ctype(fn.result)} {symbol(module.name, fn.name)}({params or "void"})'


def emit_header(module: Module, width: int) -> str:
    guard = f'RUYI_HEADER_{width}_{module.name}'
    lines = [f'#ifndef {guard}', f'#define {guard}', '', '#include <stdbool.h>',
             '#include <stddef.h>', '#include <stdint.h>', '#include <limits.h>', '',
             f'_Static_assert(sizeof(void *) * CHAR_BIT == {width} &&',
             f'               sizeof(size_t) * CHAR_BIT == {width} &&',
             f'               SIZE_MAX == UINTMAX_C({(1 << width) - 1}),',
             '               "Ruyi target width differs from host ABI");', '']
    declared = set()

    def declare(t: Type) -> None:
        if isinstance(t, str) or t in declared:
            return
        declare(t[1])
        declared.add(t)
        name = _ctype(t)
        type_guard = f'RUYI_TYPE_{_type_key(t)}'
        lines.extend([f'#ifndef {type_guard}', f'#define {type_guard}',
                      f'typedef struct {name} {{', f'    const {_ctype(t[1])} *data;',
                      '    size_t len;', f'}} {name};', '#endif', ''])

    for fn in module.functions:
        for _, t in fn.params:
            declare(t)
        declare(fn.result)
        lines.append(_signature(module, fn) + ';')
    lines.extend(['', '#endif', ''])
    return '\n'.join(lines)


class _Body:
    def __init__(self, module: Module):
        self.module = module
        self.lines = []
        self.indent = 1
        self.counter = 0

    def line(self, text: str) -> None:
        self.lines.append('    ' * self.indent + text)

    def fresh(self) -> str:
        self.counter += 1
        return f'ruyi_t_{self.counter}'

    def temp(self, t: Type, value: str) -> str:
        name = self.fresh()
        self.line(f'{_ctype(t)} {name} = {value};')
        return name

    def expr(self, e: Expr) -> str:
        args = e.args
        if e.op == 'name':
            return 'ruyi_v_' + args[0]
        if e.op == 'literal':
            value, = args
            if e.type == 'bool':
                return 'true' if value else 'false'
            if e.type == 'usize':
                return f'((size_t)UINTMAX_C({value}))'
            return 'INT32_MIN' if value == -(1 << 31) else str(value)
        if e.op == 'call':
            target, operands = args
            # Finish each nested call or checked operation before the next operand.
            values = [self.expr(operand) for operand in operands]
            return self.temp(e.type, f'{symbol(self.module.name, target)}({", ".join(values)})')
        left = self.expr(args[0])
        right = self.expr(args[1])
        if e.op == 'gt':
            return self.temp(e.type, f'{left} > {right}')
        if e.op != 'add':
            raise ValueError(f'unknown expression {e.op}')
        # Use typed operands so integer promotions also work on narrow-int hosts.
        a = self.temp(e.type, left)
        b = self.temp(e.type, right)
        if e.type == 'usize':
            overflow = f'{a} > SIZE_MAX - {b}'
        else:
            overflow = (f'({b} > 0 && {a} > INT32_MAX - {b}) || '
                        f'({b} < 0 && {a} < INT32_MIN - {b})')
        self.line(f'if ({overflow}) abort();')
        return self.temp(e.type, f'{a} + {b}')

    def block(self, statements: tuple[Stmt, ...]) -> None:
        self.indent += 1
        for stmt in statements:
            self.statement(stmt)
        self.indent -= 1

    def statement(self, stmt: Stmt) -> None:
        op, args = stmt.op, stmt.args
        if op in ('let', 'var'):
            name, t, initializer = args
            value = self.expr(initializer)
            self.line(f'{_ctype(t)} ruyi_v_{name} = {value};')
            self.line(f'(void)ruyi_v_{name};')
        elif op == 'set':
            self.line(f'ruyi_v_{args[0]} = {self.expr(args[1])};')
        elif op == 'return':
            self.line(f'return {self.expr(args[0])};')
        elif op == 'if':
            cond, yes, no = args
            self.line(f'if ({self.expr(cond)}) {{')
            self.block(yes)
            if no is not None:
                self.line('} else {')
                self.block(no)
            self.line('}')
        elif op == 'while':
            cond, body = args
            self.line('for (;;) {')
            self.indent += 1
            self.line(f'if (!({self.expr(cond)})) break;')
            self.indent -= 1
            self.block(body)
            self.line('}')
        elif op == 'for':
            name, seq, body = args
            view = self.temp(seq.type, self.expr(seq))
            index = self.fresh()
            self.line(f'for (size_t {index} = 0; {index} < {view}.len; ++{index}) {{')
            self.indent += 1
            self.line(f'{_ctype(seq.type[1])} ruyi_v_{name} = {view}.data[{index}];')
            self.line(f'(void)ruyi_v_{name};')
            self.indent -= 1
            self.block(body)
            self.line('}')
        else:
            raise ValueError(f'unknown statement {op}')


def emit_c(module: Module, width: int) -> str:
    lines = [emit_header(module, width), '#include <stdlib.h>']
    for fn in module.functions:
        body = _Body(module)
        for name, _ in fn.params:
            body.line(f'(void)ruyi_v_{name};')
        for stmt in fn.body:
            body.statement(stmt)
        lines.extend(['', _signature(module, fn) + ' {', *body.lines, '}'])
    return '\n'.join(lines) + '\n'
