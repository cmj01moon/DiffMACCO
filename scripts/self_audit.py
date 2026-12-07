"""Repository audit; no data/checkpoint access or package imports needed."""
import _bootstrap
import ast
import json
import os
import re


def audit():
    root = _bootstrap.ROOT
    source = sorted((root / "src").rglob("*.py"))
    problems = []
    stale = [r"ViT-B[/_-]32", r"7\s*[xX]\s*7", r"\b100000\b", r"\b0\.07\b", r"last 6", r"6/12"]
    for path in source:
        text = path.read_text(encoding="utf-8")
        for pattern in stale:
            if re.search(pattern, text):
                problems.append(f"{path.relative_to(root)}: stale pattern {pattern}")
        if re.search(r"[A-Z]:\\", text):
            problems.append(f"{path.relative_to(root)}: Windows absolute path")
        ast.parse(text)
    model = ast.parse((root / "src/diffmacco2/models/diffcomp.py").read_text())
    inference = next(n for n in ast.walk(model) if isinstance(n, ast.FunctionDef) and n.name == "forward_inference")
    for node in ast.walk(inference):
        if isinstance(node, ast.Attribute) and node.attr == "psm":
            problems.append("Inference references PSM")
        if isinstance(node, ast.Name) and node.id == "masked_visual_features":
            problems.append("Inference references masked encoder")
    from diffmacco2.utils.config import load_config, assert_config_parity
    assert_config_parity(load_config(root / "configs/diffcomp_clip_l14.yaml"),
                         load_config(root / "configs/diffcomp_macco_l14.yaml"))
    files = []
    for directory, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ("work", "__pycache__", ".git")]
        from pathlib import Path
        files.extend(str((Path(directory) / name).relative_to(root)).replace("\\", "/") for name in names)
    files.sort()
    output = {"status": "FAIL" if problems else "PASS", "problems": problems,
              "source_files_audited": len(source), "files_excluding_work_and_bytecode": files,
              "checks": ["stale defaults", "Windows hardcodes", "config parity", "inference AST", "source syntax"],
              "limitations": "Static checks do not establish real checkpoint or numerical equivalence"}
    (root / "outputs/self_audit.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    return bool(problems)


if __name__ == "__main__":
    raise SystemExit(audit())
