"""Command-line compiler for native-host Ruyi Core modules."""

import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from .backend import emit_c, emit_header, symbol
from .frontend import Error, Frontend


def main() -> int:
    parser = argparse.ArgumentParser(prog='python3 -m ruyi')
    parser.add_argument('source', type=Path)
    parser.add_argument('--emit', choices=('check', 'c', 'header', 'obj', 'exe'), default='obj')
    parser.add_argument('--entry', help='entry function for exe, with signature () -> i32')
    parser.add_argument('-o', '--output', type=Path)
    parser.add_argument('--cc', default=os.environ.get('CC', 'cc'), help='native C compiler executable')
    args = parser.parse_args()
    if bool(args.entry) != (args.emit == 'exe'):
        parser.error('--entry is required exactly when --emit exe is used')
    if args.output and args.emit == 'check':
        parser.error('check produces no output file')

    width = struct.calcsize('P') * 8
    try:
        frontend = Frontend(width)
        with args.source.open(encoding='utf-8', newline='') as stream:
            while chunk := stream.read(8192):
                frontend.feed(chunk)
        module = frontend.finish()
        if args.emit == 'check':
            return 0
        if args.emit == 'header':
            text = emit_header(module, width)
        else:
            text = emit_c(module, width)
        if args.emit == 'exe':
            entry = next((fn for fn in module.functions if fn.name == args.entry), None)
            if entry is None or entry.params or entry.result != 'i32':
                raise ValueError('entry must be a declared function with signature () -> i32')
            text += f'\nint main(void) {{ return {symbol(module.name, entry.name)}(); }}\n'
        dest = args.output
        if dest is None:
            if args.emit in ('header', 'c'):
                sys.stdout.write(text)
                return 0
            dest = args.source.with_suffix('.o' if args.emit == 'obj' else '.out')
        if dest.resolve() == args.source.resolve():
            raise ValueError('output would overwrite source')
        # Keep an existing artifact intact if compilation or linking fails.
        with TemporaryDirectory(dir=dest.parent) as directory:
            artifact = Path(directory) / 'output'
            if args.emit in ('header', 'c'):
                artifact.write_text(text, encoding='utf-8')
            else:
                flags = ['-c'] if args.emit == 'obj' else []
                subprocess.run([args.cc, '-std=c11', *flags, '-x', 'c', '-', '-o', artifact],
                               input=text, text=True, check=True)
            artifact.replace(dest)
        return 0
    except (Error, OSError, ValueError, subprocess.CalledProcessError, RecursionError) as exc:
        print(f'{args.source}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
