from pathlib import Path
import pandas as pd
from ftfy import fix_text
from docling.datamodel.document import DoclingDocument

def export_tables(doc: DoclingDocument, out_dir: Path, base_name: str) -> int:
    """
    Exporta tabelas do Docling para CSV (UTF-8), aplicando correção de texto (ftfy).
    """
    count = 0
    for i, table in enumerate(doc.tables):
        df: pd.DataFrame = table.export_to_dataframe()

        # Pós-processar apenas colunas textuais
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].map(
                    lambda x: fix_text(str(x)) if (x is not None and pd.notna(x)) else x
                )

        csv_path = out_dir / f"{base_name}-tabela-{i+1}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8")
        count += 1
    return count
