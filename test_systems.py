import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BUILD = Path(
    sys.argv.pop(1) if __name__ == "__main__" and len(sys.argv) > 1 else "build"
).resolve()


class Numerics(unittest.TestCase):
    def test_exact_area(self):
        a = (1 + math.sqrt(241)) / 12
        b = (19 + math.sqrt(561)) / 10
        c = 2 + math.sqrt(9.6)
        expected = (
            3 * (c - a)
            + 1.5 * math.log((1 + c) / (1 + a))
            - 5 * math.log(b / a)
            - 1.25 * (c * c - b * b)
            + 9.5 * (c - b)
        )
        for method in ("integrate", "chord"):
            out = subprocess.check_output([BUILD / method, "--roots"], text=True)
            for line, x in zip(out.splitlines(), [a, b, c]):
                self.assertAlmostEqual(float(line.split()[1][2:]), x, places=8)
            self.assertAlmostEqual(float(out.split("area=")[1]), expected, places=8)


class Shell(unittest.TestCase):
    def shell(self, line, code=0):
        with tempfile.TemporaryDirectory() as cwd:
            r = subprocess.run(
                [BUILD / "minish"],
                input=line + "\n",
                text=True,
                capture_output=True,
                timeout=5,
                cwd=cwd,
            )
            self.assertEqual(r.returncode, code, r.stderr)
            return r.stdout

    def test_group(self):
        self.assertEqual(
            self.shell("(printf a; printf b)>x; printf c>>x; cat <x|tr abc ABC"), "ABC"
        )

    def test_short_circuit(self):
        self.assertEqual(
            self.shell("false && printf no || printf yes && printf ok"), "yesok"
        )
        self.shell("true | false", 1)
        self.shell("false | true")

    def test_pipeline(self):
        self.assertEqual(self.shell("yes x | head -n 100000 | wc -l").strip(), "100000")

    def test_background(self):
        self.assertEqual(self.shell("(cat; printf x) & printf y").count("x"), 1)

    def test_errors(self):
        for invalid in (
            "echo no; (",
            "echo no &&",
            "echo no ||| echo no",
            "echo no >",
            "echo no; '",
            "echo no; ()",
            "echo no | | cat",
        ):
            self.assertEqual(self.shell(invalid, 2), "")
        self.shell("cat <missing", 1)
        self.shell("no-such-command-123456", 127)
        self.assertEqual(self.shell("printf |\nprintf recovered"), "recovered")

    def test_quoting(self):
        self.assertEqual(
            self.shell(r"""printf '<%s>' 'a|b' a\ b "" """), "<a|b><a b><>"
        )


if __name__ == "__main__":
    unittest.main()
