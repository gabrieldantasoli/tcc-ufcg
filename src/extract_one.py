# src/extract_one.py
from pathlib import Path
from dataclasses import dataclass
import re
import tempfile

from ftfy import fix_text
from pypdf import PdfReader, PdfWriter

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TesseractCliOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from .accelerator import get_device
from .table_utils import export_tables
from .config import (
    DATA_DIR, DOCS_DIR, DEFAULT_ENCODING,
    USE_OCR, TESS_LANGS, FORCE_FULL_PAGE_OCR,
    PREFER_GPU, ENABLE_DL_LAYOUT,
    OCR_ENGINE, EXTRA_LANGS,
    POSTPROCESS_FIX_TEXT,
    PAGE_SEGMENTED_OUTPUT, PAGE_SEPARATOR,
)

@dataclass
class ExtractionResult:
    out_dir: Path | None = None
    md_path: Path | None = None
    txt_path: Path | None = None
    tables_count: int = 0


# ---------- utilidades de formatação / paginação ----------
def _slugify(name: str) -> str:
    name = name.strip().strip(".")
    name = re.sub(r"[^\w\-\. ]+", "", name, flags=re.UNICODE)
    name = name.replace(" ", "_")
    return name[:150] or "documento"

def _page_header(n: int) -> str:
    return f"{PAGE_SEPARATOR} Página {n} {PAGE_SEPARATOR}"

def _fix(s: str) -> str:
    if not POSTPROCESS_FIX_TEXT or not s:
        return s
    s = fix_text(s)
    # ajustes finos comuns em documentos brasileiros
    s = s.replace("ªo", "ão")       # Missªo -> Missão
    s = s.replace("œ", "ú")         # Nœmero -> Número (casos raros)
    s = s.replace("`vel", "ável")   # respons`vel -> responsável
    return s

# Quebras de linha amigáveis para rótulos recorrentes
LABELS_RE = re.compile(r'\s+(Grupo:|Usu[aá]rio:|Data:|Assunto:|Entidade:|Classe:)', re.IGNORECASE)
MOVI_RE = re.compile(r'\s*(Movimenta[cç][aã]o:)', re.IGNORECASE)

def _format_mov_lines(s: str, *, as_markdown: bool = False) -> str:
    if not s:
        return s
    s = MOVI_RE.sub(r'\n\n\1', s)      # bloco novo para cada Movimentação:
    s = LABELS_RE.sub(r'\n\1', s)      # rótulos em linhas próprias
    s = re.sub(r'[ \t]+\n', '\n', s)   # limpa espaços no fim de linha
    if as_markdown:
        s = re.sub(r'(\n{2,})', '\n\n', s)
    return s

def _export_text_by_pages(doc, strict_text: bool, *, pdf_path: Path, converter: DocumentConverter) -> str:
    """
    1) Tenta exportar página-a-página via API do Docling.
    2) Se indisponível, faz fallback com pypdf: converte 1 página por vez.
    Em ambos os casos aplica _fix() e insere cabeçalho da página.
    """
    # Tentativa 1: API por página (dependente da versão do Docling)
    if PAGE_SEGMENTED_OUTPUT:
        pages = getattr(doc, "pages", None)
        parts = []
        if pages:
            for idx, page in enumerate(pages, start=1):
                page_md = None
                for attr in ("export_to_markdown", "to_markdown", "markdown"):
                    if hasattr(page, attr):
                        try:
                            fn = getattr(page, attr)
                            page_md = fn(strict_text=strict_text) if callable(fn) else str(fn)
                            break
                        except Exception:
                            page_md = None
                if page_md is None:
                    parts = []
                    break
                parts.append(_page_header(idx))
                pretty = _format_mov_lines(_fix(page_md), as_markdown=not strict_text)
                parts.append(pretty)
            if parts:
                return "\n\n".join(parts)

    # Tentativa 2: fallback com pypdf (garante segmentação)
    if PAGE_SEGMENTED_OUTPUT:
        try:
            reader = PdfReader(str(pdf_path))
            total = len(reader.pages)
            parts = []
            with tempfile.TemporaryDirectory() as td:
                tdir = Path(td)
                for idx in range(total):
                    writer = PdfWriter()
                    writer.add_page(reader.pages[idx])
                    one_page_pdf = tdir / f"page-{idx+1}.pdf"
                    with one_page_pdf.open("wb") as fh:
                        writer.write(fh)

                    one_res = converter.convert(one_page_pdf)
                    one_doc = one_res.document
                    page_md = one_doc.export_to_markdown(strict_text=strict_text)

                    parts.append(_page_header(idx + 1))
                    pretty = _format_mov_lines(_fix(page_md), as_markdown=not strict_text)
                    parts.append(pretty)

            if parts:
                return "\n\n".join(parts)
        except Exception:
            pass  # se algo falhar, cai no fallback final

    # Fallback final: documento inteiro
    return _format_mov_lines(_fix(doc.export_to_markdown(strict_text=strict_text)),
                             as_markdown=not strict_text)


# ---------- construção do conversor ----------
def _enable_optional_dl_components(pipeline_opts: PdfPipelineOptions, device: str) -> None:
    if not ENABLE_DL_LAYOUT:
        return
    try:
        # exemplo: ligar estágios DL quando necessário; manter vazio por padrão
        pass
    except Exception:
        pass

def build_converter(device: str) -> DocumentConverter:
    pipeline_opts = PdfPipelineOptions()

    if USE_OCR:
        # Tesseract (CPU) — robusto para pt-BR; force_full_page_ocr ignora texto embutido ruim
        langs = TESS_LANGS + EXTRA_LANGS
        ocr_opts = TesseractCliOcrOptions(
            lang=langs,
            force_full_page_ocr=FORCE_FULL_PAGE_OCR,
        )
        pipeline_opts.do_ocr = True
        pipeline_opts.ocr_options = ocr_opts

        # Se no futuro quiser EasyOCR (GPU), troque pelo bloco correspondente
        # e passe gpu=(device == "cuda") quando a sua versão do Docling suportar.

    _enable_optional_dl_components(pipeline_opts, device)
    pipeline_opts.generate_page_images = True

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)}
    )


# ---------- pipeline de extração ----------
def extract_from_pdf(pdf_path: Path) -> ExtractionResult:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe_dirname = _slugify(pdf_path.stem)

    out_dir = DATA_DIR / safe_dirname
    out_dir.mkdir(parents=True, exist_ok=True)

    out = ExtractionResult(out_dir=out_dir)

    device = get_device(prefer_gpu=PREFER_GPU)
    print(f"[docling] device={device}")

    converter = build_converter(device)
    conv_res = converter.convert(pdf_path)
    doc = conv_res.document

    md_p  = out_dir / f"{safe_dirname}.md"
    txt_p = out_dir / f"{safe_dirname}.txt"

    # Markdown segmentado + pós-processamento
    md_text = _export_text_by_pages(doc, strict_text=False, pdf_path=pdf_path, converter=converter)
    with md_p.open("w", encoding=DEFAULT_ENCODING, newline="\n") as f:
        f.write(md_text)

    # Texto puro segmentado + pós-processamento
    txt_text = _export_text_by_pages(doc, strict_text=True, pdf_path=pdf_path, converter=converter)
    with txt_p.open("w", encoding=DEFAULT_ENCODING, newline="\n") as f:
        f.write(txt_text)

    out.md_path, out.txt_path = md_p, txt_p

    # Tabelas -> CSV na mesma subpasta
    out.tables_count = export_tables(doc, out_dir, safe_dirname)

    return out


# ---------- CLI ----------
if __name__ == "__main__":
    import argparse, sys
    parser = argparse.ArgumentParser(description="Extrair informações de um PDF (UTF-8, pt-BR, GPU opcional). Gera .md e .txt segmentados por página.")
    parser.add_argument("pdf", type=str, help="Caminho do PDF (ou apenas o nome presente em docs/)")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.is_file():
        candidate = DOCS_DIR / args.pdf
        if candidate.is_file():
            pdf_path = candidate
        else:
            sys.exit(f"Arquivo não encontrado: {pdf_path} / {candidate}")

    res = extract_from_pdf(pdf_path)
    print("Extração concluída:")
    print(f"  Pasta de saída: {res.out_dir}")
    print(f"  MD  : {res.md_path}")
    print(f"  TXT : {res.txt_path}")
    print(f"  Tabelas CSV: {res.tables_count}")
