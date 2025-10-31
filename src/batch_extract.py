from pathlib import Path
from typing import Iterable

from .config import DOCS_DIR
from .extract_one import extract_from_pdf

def iter_pdfs(folder: Path) -> Iterable[Path]:
    yield from sorted(folder.glob("**/*.pdf"))

def main():
    if not DOCS_DIR.exists():
        raise SystemExit(f"Pasta de entrada não encontrada: {DOCS_DIR}")

    total = 0
    for pdf in iter_pdfs(DOCS_DIR):
        print(f"==> Processando: {pdf}")
        try:
            extract_from_pdf(pdf)
            total += 1
        except Exception as e:
            print(f"[ERRO] {pdf}: {e}")

    print(f"\nConcluído. PDFs processados: {total}")

if __name__ == "__main__":
    main()
