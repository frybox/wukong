import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from ruyi.frontend import Error, Frontend, parse


COUNT = '''(module stats
 (fn above ((value i32) (limit i32)) bool (block (return (gt value limit))))
 (fn count ((items (slice i32)) (limit i32)) usize (block
   (var total usize 0)
   (for item items (block (if (call above item limit) (block (set total (add total 1))))))
   (return total))))'''


def function(body, result='i32'):
    return f'(module test (fn start () {result} (block {body})))'


class FrontendTests(unittest.TestCase):
    def test_incremental_chunks(self):
        expected = parse(COUNT, 64)
        for size in (1, 2, 7, 4096):
            with self.subTest(size=size):
                parser = Frontend(64)
                for start in range(0, len(COUNT), size):
                    parser.feed(COUNT[start:start + size])
                self.assertEqual(parser.finish(), expected)

    def test_reject_at_completed_operand(self):
        parser = Frontend(64)
        parser.feed('(module m (fn f () i32 (block (return ')
        with self.assertRaises(Error):
            parser.feed('false)')

    def test_binding_typing_and_returns(self):
        bad = [
            '(return x)', '(let x i32 x) (return x)', '(let x i32 1) (set x 2) (return x)',
            '(var n i32 0) (if true (block (var n i32 1))) (return n)',
            '(if true (block (let n i32 1))) (return n)',
            '(if false (block (return true))) (return 1)',
            '(while true (block (return 1)))', '(return 1) (return 2)',
            '(if true (block (return 1)))', '(return (add 1 true))',
            '(if (gt 0 (int i32 1)) (block)) (return 0)',
            '(return (int usize 1))', '(return 2147483648)', '(return 01)',
            '(return (call start 1))', '(return (call later))', '(return (int bool 1))',
            '(return 1) ;', '(let if i32 0) (return 0)', '(return 1\u00a0)',
        ]
        for body in bad:
            with self.subTest(body=body), self.assertRaises(Error):
                parse(function(body), 64)
        for source in (COUNT[:-1], COUNT + ')', COUNT + '(module other)',
                       '(module m (fn f ((n i32) (n i32)) i32 (block (return n))))',
                       '(module m (fn f () i32 (block (return (call g)))) (fn g () i32 (block (return 1))))'):
            with self.subTest(source=source), self.assertRaises(Error):
                parse(source, 64)
        parse(function('(return 4294967296)', 'usize'), 64)
        with self.assertRaises(Error):
            parse(function('(return 4294967296)', 'usize'), 32)


class NativeTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.source = self.directory / 'program.ruyi'

    def compile(self, *options, success=True):
        result = subprocess.run([sys.executable, '-m', 'ruyi', self.source, *options],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stderr)
        return result

    def test_native_host(self):
        self.source.write_text(COUNT)
        self.compile('--emit', 'header', '-o', self.directory / 'program.h')
        self.compile()
        host = self.directory / 'host.c'
        host.write_text('''#include "program.h"
int main(void) {
    int32_t values[] = {3, 12, 7, 20};
    return !(ruyi_5_stats_count((ruyi_slice_i32){values, 4}, 10) == 2 &&
             ruyi_5_stats_count((ruyi_slice_i32){0}, 10) == 0);
}
''')
        exe = self.directory / 'host'
        subprocess.run([os.environ.get('CC', 'cc'), '-std=c11', host,
                        self.source.with_suffix('.o'), '-o', exe], check=True)
        subprocess.run([exe], check=True)

    def test_executable_and_trap(self):
        exe = self.directory / 'program'
        self.source.write_text(function('(var n i32 1) (while (gt (int i32 7) n) '
                                        '(block (set n (add n n)))) (return n)'))
        self.compile('--emit', 'exe', '--entry', 'start', '-o', exe)
        self.assertEqual(subprocess.run([exe]).returncode, 8)
        before = exe.read_bytes()
        self.compile('--emit', 'exe', '--entry', 'missing', '-o', exe, success=False)
        self.assertEqual(exe.read_bytes(), before)
        self.source.write_text(function('(return (add 2147483647 1))'))
        self.compile('--emit', 'exe', '--entry', 'start', '-o', exe)
        self.assertLess(subprocess.run([exe], cwd=self.directory).returncode, 0)


if __name__ == '__main__':
    unittest.main()
