"""CPU-only unittest + static audit; writes solely beneath this repository."""
import _bootstrap
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest


class RecordedResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.outcomes = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.outcomes.append({"test": str(test), "status": "PASS"})

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.outcomes.append({"test": str(test), "status": "NOT RUN", "reason": reason})

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.outcomes.append({"test": str(test), "status": "FAIL"})

    def addError(self, test, err):
        super().addError(test, err)
        self.outcomes.append({"test": str(test), "status": "FAIL"})


def main():
    root = _bootstrap.ROOT
    os.chdir(root)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / "tests"))
    work = root / "work"
    work.mkdir(exist_ok=True)
    for name in ("TMP", "TEMP", "TMPDIR"):
        os.environ[name] = str(work)
    if importlib.util.find_spec("torch"):
        import torch
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(42)
    files = sorted(root.glob("src/**/*.py")) + sorted(root.glob("scripts/*.py")) + sorted(root.glob("tests/*.py"))
    for path in files:
        source = path.read_text(encoding="utf-8")
        compile(source, str(path), "exec")
        ast.parse(source)
    suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2, resultclass=RecordedResult).run(suite)
    report = {"static_compile": {"status": "PASS", "files": len(files)},
              "tests_run": result.testsRun, "passed": result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
              "failed": [(str(t), msg) for t, msg in result.failures + result.errors],
              "not_run": [(str(t), reason) for t, reason in result.skipped],
              "results": result.outcomes, "evidence": __import__("helpers").EVIDENCE,
              "implementation_revision": json.loads((root / "configs/diffcomp_clip_l14.yaml").read_text())["implementation_revision"],
              "torch_version": torch.__version__ if importlib.util.find_spec("torch") else None,
              "audited_sha256": {str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in files + sorted((root / "configs").glob("*.yaml"))},
              "cuda_used": False, "server_access": False}
    output = root / "outputs/local_test_results.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
