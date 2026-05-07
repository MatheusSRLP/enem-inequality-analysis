import pandas as pd
import pytest

from src.data.cleaner import clean_enem_data


def _make_df(**kwargs) -> pd.DataFrame:
    base = {
        "NU_NOTA_MT": [600.0, None, 700.0],
        "NU_NOTA_LC": [550.0, 580.0, None],
        "NU_NOTA_CN": [620.0, 610.0, 630.0],
        "NU_NOTA_CH": [590.0, 600.0, 610.0],
        "NU_NOTA_REDACAO": [640.0, 660.0, 680.0],
        "CO_MUNICIPIO_ESC": [1234567, None, 7654321],
        "TP_ESCOLA": [2, 1, 2],
        "Q006": ["C", "D", "E"],
        "TP_SEXO": ["F", "M", "F"],
        "TP_COR_RACA": [1, 3, 2],
    }
    base.update(kwargs)
    return pd.DataFrame(base)


def test_drops_rows_without_municipality():
    df = _make_df()
    result = clean_enem_data(df)
    assert result["CO_MUNICIPIO_ESC"].notna().all()


def test_drops_rows_with_all_scores_missing():
    df = _make_df(
        NU_NOTA_MT=[None, None, 700.0],
        NU_NOTA_LC=[None, 580.0, None],
        NU_NOTA_CN=[None, 610.0, 630.0],
        NU_NOTA_CH=[None, 600.0, 610.0],
        NU_NOTA_REDACAO=[None, 660.0, 680.0],
        CO_MUNICIPIO_ESC=[1234567, 2345678, 7654321],
    )
    result = clean_enem_data(df)
    assert len(result) == 2


def test_municipality_cast_to_int():
    df = _make_df()
    result = clean_enem_data(df)
    assert result["CO_MUNICIPIO_ESC"].dtype == int


def test_scores_cast_to_float():
    df = _make_df()
    result = clean_enem_data(df)
    assert result["NU_NOTA_MT"].dtype == float
