import logging

import pandas as pd

logger = logging.getLogger(__name__)

SCORE_COLUMNS = ["NU_NOTA_MT", "NU_NOTA_LC", "NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_REDACAO"]


def summarize_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula estatísticas descritivas das notas do ENEM.

    Args:
        df: DataFrame limpo com colunas de notas.

    Returns:
        DataFrame com média, mediana, desvio padrão, mín e máx por área.
    """
    score_cols = [c for c in SCORE_COLUMNS if c in df.columns]
    summary = df[score_cols].agg(["mean", "median", "std", "min", "max"])
    logger.info("Estatísticas descritivas calculadas para %d colunas.", len(score_cols))
    return summary.T.rename_axis("area").reset_index()
