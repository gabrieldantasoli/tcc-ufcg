from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT_DIR / "docs"
DATA_DIR = ROOT_DIR / "data"

EXPORT_JSON = True
EXPORT_MD = True
EXPORT_TXT = True
EXPORT_HTML = True
EXPORT_TABLES_CSV = True

# ===== OCR =====
# Opções: "tesseract" (CPU) | "easyocr" (GPU/CPU)
OCR_ENGINE = "tesseract"          # troque para "easyocr" se quiser GPU
USE_OCR = True
TESS_LANGS = ["por"]              # português
FORCE_FULL_PAGE_OCR = True        # **importante** p/ ignorar texto embutido ruim
TESS_PSM = 6                      # bloco de texto uniforme
TESS_OEM = 1                      # LSTM
# se quiser misturar inglês (às vezes ajuda):
EXTRA_LANGS = []                  # ex: ["eng"]

DEFAULT_ENCODING = "utf-8"
TESSDATA_PREFIX = os.getenv("TESSDATA_PREFIX", None)

# GPU
PREFER_GPU = True
ENABLE_DL_LAYOUT = False          # deixe False por ora

# Pós-processamento de texto
POSTPROCESS_FIX_TEXT = True       # usar ftfy para arrumar mojibake

# Segmentação por página
PAGE_SEGMENTED_OUTPUT = True
PAGE_SEPARATOR = "-" * 30  # linha da faixa
