"""Typed program tree shared by the incremental parser and native backend."""

from dataclasses import dataclass
from typing import TypeAlias

Type: TypeAlias = str | tuple[str, 'Type']


@dataclass(frozen=True)
class Expr:
    op: str
    type: Type
    args: tuple


@dataclass(frozen=True)
class Stmt:
    op: str
    args: tuple


@dataclass(frozen=True)
class Function:
    name: str
    params: tuple[tuple[str, Type], ...]
    result: Type
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class Module:
    name: str
    functions: tuple[Function, ...]
