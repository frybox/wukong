"""Incremental lexer, parser and type checker for Ruyi Core v0.1."""

import re
from typing import NamedTuple

from .nodes import Expr, Function, Module, Stmt


class Error(ValueError):
    def __init__(self, line, column, message):
        self.line = line
        self.column = column
        super().__init__(f"{line}:{column}: {message}")


class _Token(NamedTuple):
    text: str
    line: int
    column: int

    def error(self, message):
        return Error(self.line, self.column, message)

    def require(self, text):
        if self.text != text:
            raise self.error(f"expected {text!r}")

    def name(self):
        if not _NAME.fullmatch(self.text) or self.text in _RESERVED:
            raise self.error("expected an identifier")
        return self.text


_NAME = re.compile(r'[A-Za-z_][A-Za-z_0-9]*')
_DECIMAL = re.compile(r'-?(?:0|[1-9][0-9]*)')
_INTEGERS = ('i32', 'usize')
_RESERVED = set('module fn i32 usize bool slice block let var set if while for return true false int add gt call'.split())


def _type_name(typ):
    depth = 0
    while isinstance(typ, tuple):
        depth += 1
        typ = typ[1]
    return '(slice ' * depth + typ + ')' * depth


def _check_type(token, actual, expected):
    if expected is None:
        return
    left, right = actual, expected
    while isinstance(left, tuple) and isinstance(right, tuple):
        left, right = left[1], right[1]
    if left != right:
        raise token.error(f'expected {_type_name(expected)}, got {_type_name(actual)}')


class _Parser:
    def __init__(self, width):
        self.width = width
        self.functions = {}
        self.values = {}
        self.result = None

    def module(self):
        (yield).require('(')
        (yield).require('module')
        name = (yield).name()
        functions = []
        token = yield
        while token.text != ')':
            token.require('(')
            functions.append((yield self.function()))
            token = yield
        token = yield
        if token.text:
            raise token.error('unexpected input after module')
        return Module(name, tuple(functions))

    def function(self):
        (yield).require('fn')
        token = yield
        name = token.name()
        if name in self.functions:
            raise token.error(f'duplicate function {name!r}')
        (yield).require('(')
        params = []
        token = yield
        while token.text != ')':
            token.require('(')
            param = self.fresh((yield))
            typ = yield self.type()
            (yield).require(')')
            params.append((param, typ))
            self.values[param] = (typ, False)
            token = yield
        self.result = yield self.type()
        params = tuple(params)
        self.functions[name] = (params, self.result)
        body, returns, end = yield self.block((yield))
        if not returns:
            raise end.error('function body must guarantee return')
        (yield).require(')')
        self.values.clear()
        return Function(name, params, self.result, body)

    def type(self):
        token = yield
        depth = 0
        while token.text == '(':
            (yield).require('slice')
            depth += 1
            token = yield
        typ = token.text
        if typ not in ('i32', 'usize', 'bool'):
            raise token.error('expected a type')
        for _ in range(depth):
            (yield).require(')')
            typ = ('slice', typ)
        return typ

    def fresh(self, token):
        name = token.name()
        if name in self.values:
            raise token.error(f'value {name!r} is already visible')
        return name

    def binding(self, token):
        name = token.name()
        if name not in self.values:
            raise token.error(f'unknown value {name!r}')
        return self.values[name]

    def block(self, opening):
        opening.require('(')
        (yield).require('block')
        statements = []
        locals_ = []
        returns = False
        token = yield
        while token.text != ')':
            token.require('(')
            if returns:
                raise token.error('statement follows a guaranteed return')
            stmt, returns = yield self.statement(locals_)
            statements.append(stmt)
            token = yield
        for name in locals_:
            del self.values[name]
        return tuple(statements), returns, token

    def statement(self, locals_):
        token = yield
        op = token.text
        returns = False
        if op in ('let', 'var'):
            name = self.fresh((yield))
            typ = yield self.type()
            expr = yield self.expr(typ)
            args = (name, typ, expr)
            self.values[name] = (typ, op == 'var')
            locals_.append(name)
        elif op == 'set':
            target = yield
            typ, mutable = self.binding(target)
            if not mutable:
                raise target.error(f'{target.text!r} is immutable')
            args = (target.text, (yield self.expr(typ)))
        elif op == 'return':
            args = ((yield self.expr(self.result)),)
            returns = True
        elif op in ('while', 'if'):
            cond = yield self.expr('bool')
            body, body_returns, _ = yield self.block((yield))
            if op == 'while':
                args = (cond, body)
            else:
                token = yield
                alternate = None
                if token.text != ')':
                    alternate, alt_returns, _ = yield self.block(token)
                    returns = body_returns and alt_returns
                    (yield).require(')')
                return Stmt(op, (cond, body, alternate)), returns
        elif op == 'for':
            name = self.fresh((yield))
            start = yield
            sequence = yield self.expr(None, start)
            if not isinstance(sequence.type, tuple):
                raise start.error('for requires a slice')
            self.values[name] = (sequence.type[1], False)
            body, _, _ = yield self.block((yield))
            del self.values[name]
            args = (name, sequence, body)
        else:
            raise token.error('expected a statement keyword')
        (yield).require(')')
        return Stmt(op, args), returns

    def integer(self, token, typ):
        text = token.text
        if not _DECIMAL.fullmatch(text):
            raise token.error('expected a decimal integer')
        if typ not in _INTEGERS:
            raise token.error('integer literal requires an expected integer type')
        negative = text.startswith('-')
        width = 31 if typ == 'i32' else self.width
        value = 0
        for digit in text[int(negative):]:
            value = value * 10 + ord(digit) - ord('0')
            if value.bit_length() > width:
                if not (typ == 'i32' and negative and value == 1 << 31):
                    raise token.error(f'integer literal out of range for {typ}')
        if negative and value and typ == 'usize':
            raise token.error('integer literal out of range for usize')
        return Expr('literal', typ, (-value if negative else value,))

    def expr(self, expected, token=None):
        if token is None:
            token = yield
        if token.text == '(':
            head = yield
            op = head.text
            if op == 'int':
                typ = yield
                if typ.text not in _INTEGERS:
                    raise typ.error('expected an integer type')
                expr = self.integer((yield), typ.text)
            elif op in ('add', 'gt'):
                start = yield
                operand_type = expected if op == 'add' and expected in _INTEGERS else None
                left = yield self.expr(operand_type, start)
                if left.type not in _INTEGERS:
                    raise start.error(f'{op} requires integer operands')
                right = yield self.expr(left.type)
                expr = Expr(op, 'bool' if op == 'gt' else left.type, (left, right))
            elif op == 'call':
                target = yield
                name = target.name()
                if name not in self.functions:
                    raise target.error(f'unknown function {name!r}')
                params, result = self.functions[name]
                _check_type(target, result, expected)
                args = []
                for _, typ in params:
                    args.append((yield self.expr(typ)))
                expr = Expr(op, result, (name, tuple(args)))
            else:
                raise head.error('expected an expression keyword')
            (yield).require(')')
        elif token.text in ('true', 'false'):
            expr = Expr('literal', 'bool', (token.text == 'true',))
        elif token.text.startswith(tuple('-0123456789')):
            expr = self.integer(token, expected)
        else:
            typ, _ = self.binding(token)
            expr = Expr('name', typ, (token.text,))
        _check_type(token, expr.type, expected)
        return expr


class Frontend:
    def __init__(self, width: int):
        if type(width) is not int or width < 1:
            raise Error(1, 1, 'pointer width must be a positive integer')
        self._line = self._column = 1
        self._after_cr = False
        self._atom = []
        self._start = (1, 1)
        root = _Parser(width).module()
        self._stack = [root]
        next(root)
        self._module = None
        self._error = None

    def _send(self, token):
        # Each production yields None for a token or a child production to run.
        value = token
        while self._stack:
            try:
                child = self._stack[-1].send(value)
            except StopIteration as done:
                self._stack.pop()
                value = done.value
            except Error as error:
                self._error = error
                raise
            else:
                if child is None:
                    return
                self._stack.append(child)
                value = None
        self._module = value

    def _flush(self):
        if self._atom:
            token = _Token(''.join(self._atom), *self._start)
            self._atom.clear()
            self._send(token)

    def feed(self, text: str):
        if self._error:
            raise self._error
        if self._module is not None:
            raise Error(self._line, self._column, 'input already finished')
        for char in text:
            if char in '() \t\r\n\v\f':
                self._flush()
                if char in '()':
                    self._send(_Token(char, self._line, self._column))
            elif char.isascii() and (char.isalnum() or char in '_-'):
                if not self._atom:
                    self._start = (self._line, self._column)
                self._atom.append(char)
            else:
                self._error = Error(self._line, self._column, f'invalid character {char!r}')
                raise self._error
            if char == '\r' or (char == '\n' and not self._after_cr):
                self._line += 1
                self._column = 1
            elif char != '\n':
                self._column += 1
            self._after_cr = char == '\r'

    def finish(self) -> Module:
        if self._error:
            raise self._error
        if self._module is None:
            self._flush()
            self._send(_Token('', self._line, self._column))
        return self._module


def parse(source: str, width: int) -> Module:
    frontend = Frontend(width)
    frontend.feed(source)
    return frontend.finish()
