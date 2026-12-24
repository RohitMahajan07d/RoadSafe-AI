"""
Static check to enforce Process Rule R6 and Section S0.d:
Held-out TEST labels are read ONLY by scripts/final_evaluation.py, once.

Scans all Python files across the repository (excluding scripts/final_evaluation.py,
scripts/create_split.py, and this checker) to verify that no script accesses
test set rows and reads labels/targets (Severity, high_impact, y_test, etc.).
"""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def check_leakage():
    splits_file = ROOT / "data" / "splits" / "states.json"
    if not splits_file.exists():
        print("ERROR: data/splits/states.json does not exist!")
        sys.exit(1)
        
    with open(splits_file, "r", encoding="utf-8") as f:
        split_data = json.load(f)
        
    test_states = set(split_data.get("test_states", []))
    print(f"Auditing repository against {len(test_states)} frozen TEST states: {sorted(list(test_states))}")
    
    violations = []
    
    # Audit all python files
    py_files = list(ROOT.rglob("*.py"))
    
    exempt_files = {
        (ROOT / "scripts" / "final_evaluation.py").resolve(),
        (ROOT / "scripts" / "create_split.py").resolve(),
        (ROOT / "scripts" / "check_test_leakage.py").resolve(),
    }
    
    for p in py_files:
        if p.resolve() in exempt_files:
            continue
        if any(part in [".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", "dist"] for part in p.parts):
            continue
            
        rel = p.relative_to(ROOT).as_posix()
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
            
        # Check 1: Loading states.json and accessing test_states directly
        if "states.json" in content and "test_states" in content:
            # Check if this script accesses labels
            if any(term in content for term in ["Severity", "high_impact", "y_test", "target"]):
                violations.append((rel, "Loads states.json, queries test_states, and accesses target label terms."))
                
        # Check 2: Direct hardcoding of TEST state set and filtering for labels
        # If >= 4 test states are hardcoded together in an array/set
        state_matches = [s for s in test_states if f"'{s}'" in content or f'"{s}"' in content]
        if len(state_matches) >= 4 and any(term in content for term in ["Severity", "high_impact", "y_test", "y_val", "y_true"]):
            violations.append((rel, f"Hardcodes test states {state_matches} in conjunction with target labels."))
            
        # Check 3: Reading split column 'TEST' with target
        if "'TEST'" in content or '"TEST"' in content:
            if any(term in content for term in ["Severity", "high_impact", "y_test"]):
                violations.append((rel, "References 'TEST' split token alongside target labels."))

    if violations:
        print("\nFAILED: Static leakage check detected violations:")
        for v in violations:
            print(f"  [VIOLATION] {v[0]}: {v[1]}")
        sys.exit(1)
        
    print("PASS: Static check confirmed: Zero files outside scripts/final_evaluation.py access held-out TEST labels.")
    sys.exit(0)

if __name__ == "__main__":
    check_leakage()
