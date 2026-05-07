import logging

import pandas as pd

logger = logging.getLogger(__name__)

SCORE_COLUMNS = ["NU_NOTA_MT", "NU_NOTA_LC", "NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_REDACAO"]


def clean_enem_data(df: pd.DataFrame) -> pd.DataFrame:
    """Executa o pipeline completo de limpeza dos microdados do ENEM.

    Args:
        df: DataFrame bruto carregado por loader.load_enem_data().

    Returns:
        DataFrame limpo e pronto para análise.
    """
    logger.info("Iniciando limpeza: %d linhas, %d colunas.", *df.shape)

    df = _drop_missing_municipality(df)
    df = _drop_rows_without_any_score(df)
    df = _cast_types(df)

    logger.info("Limpeza concluída: %d linhas restantes.", len(df))
    return df


def _drop_missing_municipality(df: pd.DataFrame) -> pd.DataFrame:
    """Remove linhas sem código de município da escola."""
    before = len(df)
    df = df.dropna(subset=["CO_MUNICIPIO_ESC"])
    removed = before - len(df)
    if removed:
        logger.warning("Removidas %d linhas sem município da escola.", removed)
    return df


def _drop_rows_without_any_score(df: pd.DataFrame) -> pd.DataFrame:
    """Remove linhas em que todos os campos de nota estão ausentes (ausentes no exame)."""
    before = len(df)
    score_cols = [c for c in SCORE_COLUMNS if c in df.columns]
    df = df.dropna(subset=score_cols, how="all")
    removed = before - len(df)
    if removed:
        logger.info("Removidas %d linhas sem nenhuma nota registrada.", removed)
    return df


def _cast_types(df: pd.DataFrame) -> pd.DataFrame:
    """Garante tipos corretos para as colunas principais."""
    df = df.copy()
    df["CO_MUNICIPIO_ESC"] = df["CO_MUNICIPIO_ESC"].astype(int)

    score_cols = [c for c in SCORE_COLUMNS if c in df.columns]
    df[score_cols] = df[score_cols].astype(float)

    return df
