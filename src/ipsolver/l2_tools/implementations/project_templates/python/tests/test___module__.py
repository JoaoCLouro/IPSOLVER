import importlib
import sys
import unittest
from pathlib import Path

# The package lives in src/, which `unittest discover -s tests` does not put on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class PackageTest(unittest.TestCase):
    def test_package_imports(self):
        module = importlib.import_module("__PROJECT_NAME__".replace("-", "_"))
        self.assertIsNotNone(module)


if __name__ == "__main__":
    unittest.main()
