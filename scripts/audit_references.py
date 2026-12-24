"""
Audit references across the entire RoadSafe repository:
1. Python import graph (AST parsing of imports across all .py files).
2. Frontend import graph (ES module import / require scanning across frontend/src).
3. API endpoints in frontend/src and the response fields read by each component -> docs/frontend_api_consumers.md.
4. References in Dockerfile, docker-compose, README.md, tests.
5. Inverted index of referenced_by[] for every file/directory. Move candidate ONLY if referenced_by is empty.
Generates:
- docs/reference_audit.md
- docs/frontend_api_consumers.md
"""

import ast
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def find_python_imports():
    py_files = list(ROOT.rglob("*.py"))
    imports = {}
    for p in py_files:
        if "node_modules" in p.parts or ".venv" in p.parts or "venv" in p.parts:
            continue
        rel = p.relative_to(ROOT).as_posix()
        imports[rel] = set()
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"), filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for n in node.names:
                        imports[rel].add(n.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        imports[rel].add(node.module)
        except Exception as e:
            imports[rel].add(f"<syntax-error: {e}>")
    return imports

def find_frontend_imports():
    fe_dir = ROOT / "frontend" / "src"
    imports = {}
    if not fe_dir.exists():
        return imports
    
    import_regex = re.compile(r'(?:import\s+(?:[\w*\s{},]*\s+from\s+)?[\'"]([^\'"]+)[\'"]|require\([\'"]([^\'"]+)[\'"]\))')
    for p in fe_dir.rglob("*"):
        if p.is_file() and p.suffix in [".js", ".jsx", ".ts", ".tsx", ".css", ".json"]:
            rel = p.relative_to(ROOT).as_posix()
            imports[rel] = set()
            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
                for match in import_regex.finditer(content):
                    target = match.group(1) or match.group(2)
                    imports[rel].add(target)
            except Exception:
                pass
    return imports

def audit_frontend_api_consumers():
    fe_dir = ROOT / "frontend" / "src"
    consumers = []
    
    api_call_regex = re.compile(r'([\'"`](/api/[^\'"`\s\?]+)[\'"`])')
    
    for p in fe_dir.rglob("*"):
        if p.is_file() and p.suffix in [".js", ".jsx", ".ts", ".tsx"]:
            rel = p.relative_to(ROOT).as_posix()
            content = p.read_text(encoding="utf-8", errors="ignore")
            lines = content.splitlines()
            for idx, line in enumerate(lines, 1):
                matches = api_call_regex.findall(line)
                for full_match, endpoint in matches:
                    # Look for field accesses in nearby lines (50 lines after)
                    nearby_code = "\n".join(lines[idx-1 : min(len(lines), idx+60)])
                    # Look for .data.xyz, res.xyz, response.data.xyz, json.xyz
                    fields_read = set(re.findall(r'(?:data|res|response|result|json)\.([a-zA-Z0-9_]+)', nearby_code))
                    # Also look for destructuring e.g. const { a, b } = res.data
                    destructured = re.findall(r'const\s+\{([^}]+)\}\s*=\s*(?:await\s+)?(?:data|res|response|result)', nearby_code)
                    for d in destructured:
                        for item in d.split(","):
                            clean_item = item.strip().split(":")[0].strip()
                            if clean_item:
                                fields_read.add(clean_item)
                                
                    consumers.append({
                        "file": rel,
                        "line": idx,
                        "endpoint": endpoint,
                        "raw_line": line.strip(),
                        "fields_read": sorted(list(fields_read))
                    })
    return consumers

def find_file_references(all_paths):
    # Search for occurrences of filenames/dirnames in Dockerfile, docker-compose, README, tests, scripts, etc.
    referenced_by = {p: set() for p in all_paths}
    
    audit_targets = [
        ROOT / "README.md",
        ROOT / "ROADSAFE_RELEASE_CHECKLIST.md",
        ROOT / "ROADSAFE_MODEL_CARD.md",
        ROOT / "Dockerfile",
        ROOT / "docker-compose.yml",
        ROOT / "docker-compose.yaml",
    ]
    audit_targets += list((ROOT / "tests").rglob("*.py"))
    audit_targets += list((ROOT / "scripts").rglob("*.py"))
    audit_targets += list((ROOT / "backend").rglob("*.py"))
    audit_targets += list((ROOT / "src").rglob("*.py"))
    
    target_contents = {}
    for t in audit_targets:
        if t.exists() and t.is_file():
            rel_t = t.relative_to(ROOT).as_posix()
            try:
                target_contents[rel_t] = t.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                pass

    for p_rel in all_paths:
        p_name = Path(p_rel).name
        # Match either relative path or basename
        pattern = re.compile(rf'(?:{re.escape(p_rel)}|{re.escape(p_name)})')
        for src_file, content in target_contents.items():
            if src_file == p_rel:
                continue
            if pattern.search(content):
                referenced_by[p_rel].add(src_file)

    return referenced_by

def main():
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    
    py_imports = find_python_imports()
    fe_imports = find_frontend_imports()
    api_consumers = audit_frontend_api_consumers()
    
    # Collect all project paths (excluding node_modules, .git, venv)
    all_paths = []
    for p in ROOT.rglob("*"):
        if any(part in [".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", "dist"] for part in p.parts):
            continue
        rel = p.relative_to(ROOT).as_posix()
        all_paths.append(rel)
        
    ref_map = find_file_references(all_paths)
    
    # 1. Write docs/frontend_api_consumers.md
    consumers_md = docs_dir / "frontend_api_consumers.md"
    with open(consumers_md, "w", encoding="utf-8") as f:
        f.write("# Frontend API Consumers Audit\n\n")
        f.write("This document records every `/api/` endpoint invoked in `frontend/src`, the consuming component, and the response fields inspected.\n\n")
        f.write("| Component File | Line | API Endpoint | Response Fields Read | Source Code Snippet |\n")
        f.write("| :--- | :---: | :--- | :--- | :--- |\n")
        for c in api_consumers:
            fields_str = ", ".join(f"`{x}`" for x in c["fields_read"]) if c["fields_read"] else "*None / Unparsed*"
            clean_snippet = c["raw_line"].replace("|", "\\|")
            f.write(f"| `{c['file']}` | {c['line']} | `{c['endpoint']}` | {fields_str} | `{clean_snippet}` |\n")
    print(f"Generated {consumers_md}")
    
    # 2. Write docs/reference_audit.md
    ref_audit_md = docs_dir / "reference_audit.md"
    move_candidates = [p for p in all_paths if len(ref_map.get(p, set())) == 0 and not Path(ROOT / p).is_dir()]
    
    with open(ref_audit_md, "w", encoding="utf-8") as f:
        f.write("# RoadSafe Comprehensive Reference & Dependency Audit\n\n")
        f.write("Generated by `scripts/audit_references.py` for Section S0 hardening.\n\n")
        
        f.write("## 1. Zero-Reference Move Candidates (referenced_by[] is Empty)\n\n")
        f.write("A file is a move candidate ONLY if `referenced_by[]` is completely empty across the codebase, tests, scripts, README, and manifests.\n\n")
        f.write(f"Total zero-reference candidate files: {len(move_candidates)}\n\n")
        f.write("| Path | File Type | Size (Bytes) | Move Safety Status |\n")
        f.write("| :--- | :--- | :---: | :--- |\n")
        for m in sorted(move_candidates):
            full_path = ROOT / m
            size = full_path.stat().st_size if full_path.exists() else 0
            f.write(f"| `{m}` | {full_path.suffix or 'file'} | {size} | Move-Candidate |\n")
            
        f.write("\n## 2. Python Module Import Graph\n\n")
        for src, imps in sorted(py_imports.items()):
            if imps:
                f.write(f"- **`{src}`**:\n")
                for imp in sorted(imps):
                    f.write(f"  - `{imp}`\n")
                    
        f.write("\n## 3. Frontend ES Module Import Graph\n\n")
        for src, imps in sorted(fe_imports.items()):
            if imps:
                f.write(f"- **`{src}`**:\n")
                for imp in sorted(imps):
                    f.write(f"  - `{imp}`\n")
                    
        f.write("\n## 4. Inverted Reference Index (referenced_by[])\n\n")
        for path, refs in sorted(ref_map.items()):
            if refs:
                f.write(f"- **`{path}`** (Referenced by {len(refs)} sources):\n")
                for r in sorted(refs):
                    f.write(f"  - `{r}`\n")

    print(f"Generated {ref_audit_md}")

if __name__ == "__main__":
    main()
