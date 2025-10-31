from ftfy import fix_text

from pathlib import Path
from dataclasses import dataclass
import re

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TesseractCliOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import ImageRefMode

from .config import (
    DATA_DIR, DOCS_DIR, DEFAULT_ENCODING,
    USE_OCR, TESS_LANGS, FORCE_FULL_PAGE_OCR,
    PREFER_GPU, ENABLE_DL_LAYOUT,
    OCR_ENGINE, EXTRA_LANGS, TESS_PSM, TESS_OEM,
    POSTPROCESS_FIX_TEXT,
)
from .table_utils import export_tables
from .accelerator import get_device
from .config import POSTPROCESS_FIX_TEXT

@dataclass
class ExtractionResult:
    out_dir: Path | None = None
    json_path: Path | None = None
    md_path: Path | None = None
    txt_path: Path | None = None
    html_path: Path | None = None
    tables_count: int = 0

def _slugify(name: str) -> str:
    # tira extensão, espaços viram _, remove chars problemáticos
    name = name.strip().strip(".")
    name = re.sub(r"[^\w\-\. ]+", "", name, flags=re.UNICODE)
    name = name.replace(" ", "_")
    # evita nomes gigantescos
    return name[:150] or "documento"

def _enable_optional_dl_components(pipeline_opts: PdfPipelineOptions, device: str) -> None:
    if not ENABLE_DL_LAYOUT:
        return
    try:
        # plugue aqui componentes DL quando quiser; eles podem usar `device`
        pass
    except Exception:
        pass

def _fix(s: str) -> str:
    if not POSTPROCESS_FIX_TEXT or not s:
        return s
    # ftfy resolve a maioria de "Ã§Ã£o", "MISSÃƒO" etc.
    s = fix_text(s)
    # ajustes finos comuns em documentos brasileiros
    s = s.replace("ªo", "ão")      # Missªo -> Missão
    s = s.replace("œ", "ú")        # Nœmero -> Número (pior caso)
    s = s.replace("`vel", "ável")  # respons`vel -> responsável
    # adicione outros pares se encontrar recorrência
    return s

def build_converter(device: str) -> DocumentConverter:
    pipeline_opts = PdfPipelineOptions()

    if USE_OCR:
        # Tesseract (CPU) — recomendado começar por aqui
        langs = TESS_LANGS + EXTRA_LANGS
        ocr_opts = TesseractCliOcrOptions(
            lang=langs,
            force_full_page_ocr=FORCE_FULL_PAGE_OCR,
        )
        pipeline_opts.do_ocr = True
        pipeline_opts.ocr_options = ocr_opts  # <- só isso; nada de ocr_engine

        # Se quiser tentar EasyOCR (GPU) depois, substitua o bloco acima por:
        # try:
        #     from docling.datamodel.pipeline_options import EasyOcrOptions
        #     ocr_opts = EasyOcrOptions(lang=["pt"], gpu=(device == "cuda"))
        #     pipeline_opts.do_ocr = True
        #     pipeline_opts.ocr_options = ocr_opts
        # except Exception:
        #     pass  # cai no Tesseract se EasyOCR não estiver disponível

    _enable_optional_dl_components(pipeline_opts, device)
    pipeline_opts.generate_page_images = True

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)}
    )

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

    json_p = out_dir / f"{safe_dirname}.json"
    html_p = out_dir / f"{safe_dirname}.html"
    md_p   = out_dir / f"{safe_dirname}.md"
    txt_p  = out_dir / f"{safe_dirname}.txt"

    # Salvar JSON/HTML direto do Docling
    doc.save_as_json(json_p, image_mode=ImageRefMode.PLACEHOLDER)
    doc.save_as_html(html_p, image_mode=ImageRefMode.EMBEDDED)

    # Markdown com pós-processamento (UTF-8)
    md_text = _fix(doc.export_to_markdown(strict_text=False))
    with md_p.open("w", encoding=DEFAULT_ENCODING, newline="\n") as f:
        f.write(md_text)

    # Texto puro com pós-processamento (UTF-8)
    txt_text = _fix(doc.export_to_markdown(strict_text=True))
    with txt_p.open("w", encoding=DEFAULT_ENCODING, newline="\n") as f:
        f.write(txt_text)

    out.json_path, out.md_path, out.html_path, out.txt_path = json_p, md_p, html_p, txt_p

    # Tabelas -> CSV na mesma subpasta
    out.tables_count = export_tables(doc, out_dir, safe_dirname)

    return out

if __name__ == "__main__":
    import argparse, sys
    from .config import DOCS_DIR
    parser = argparse.ArgumentParser(description="Extrair informações de um PDF (UTF-8, pt-BR, GPU opcional).")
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
    print(f"  JSON: {res.json_path}")
    print(f"  MD  : {res.md_path}")
    print(f"  TXT : {res.txt_path}")
    print(f"  HTML: {res.html_path}")
    print(f"  Tabelas CSV: {res.tables_count}")
