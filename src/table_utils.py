from pathlib import Path
import pandas as pd
from ftfy import fix_text
from docling.datamodel.document import DoclingDocument

def _get_table_page(table) -> int | None:
    # tenta campos comuns
    for attr in ("page_no", "page_number", "page_index", "page"):
        if hasattr(table, attr):
            try:
                val = getattr(table, attr)
                # alguns são 0-based; normaliza para 1-based
                return int(val) + 1 if attr in ("page_index",) else int(val)
            except Exception:
                pass
    # tenta via bbox
    if hasattr(table, "bbox") and hasattr(table.bbox, "page"):
        try:
            return int(table.bbox.page) + 1
        except Exception:
            pass
    return None

def export_tables(doc: DoclingDocument, out_dir: Path, base_name: str) -> int:
    count = 0
    for i, table in enumerate(doc.tables, start=1):
        df: pd.DataFrame = table.export_to_dataframe()

        # fix texto célula
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].map(lambda x: fix_text(str(x)) if pd.notna(x) else x)

        page = _get_table_page(table)
        if page is not None:
            csv_path = out_dir / f"{base_name}-p{page}-tabela-{i}.csv"
        else:
            csv_path = out_dir / f"{base_name}-tabela-{i}.csv"

        df.to_csv(csv_path, index=False, encoding="utf-8")
        count += 1
    return count
