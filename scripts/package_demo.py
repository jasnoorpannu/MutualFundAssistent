"""Create a runtime-only demonstration archive without local caches or secrets."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dist" / "investment-assistant-demo.zip"


def main() -> None:
    files = [ROOT / "README.md", ROOT / "requirements.txt"]
    files.extend((ROOT / "src").rglob("*.py"))
    files.extend(ROOT / "scripts" / name for name in ("__init__.py", "run_eval.py", "validate_tickers.py"))
    files.extend(ROOT / "data" / name for name in (
        "companies.json", "holdings.json", "eval_queries.jsonl", "CLE_ Tasks- Sachin Rawat.pdf",
    ))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(OUTPUT, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT))
    print(f"Created {OUTPUT}")


if __name__ == "__main__":
    main()
