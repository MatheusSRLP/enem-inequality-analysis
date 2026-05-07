import logging
import zipfile
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Absolute path derived from this file's location — works regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"

ENEM_COLUMNS_OF_INTEREST = [
    "NU_NOTA_MT",
    "NU_NOTA_LC",
    "NU_NOTA_CN",
    "NU_NOTA_CH",
    "NU_NOTA_REDACAO",
    "CO_MUNICIPIO_ESC",
    "SG_UF_ESC",
    # TP_ESCOLA coding in 2022: 1=not enrolled, 2=public, 3=private
    "TP_ESCOLA",
    # TP_DEPENDENCIA_ADM_ESC: 1=Federal, 2=State, 3=Municipal, 4=Private
    "TP_DEPENDENCIA_ADM_ESC",
    "Q006",
    "TP_SEXO",
    "TP_COR_RACA",
]


def load_enem_data(year: int, sample_frac: float = 1.0) -> pd.DataFrame:
    """Carrega os microdados do ENEM para um dado ano.

    Args:
        year: Ano do exame (ex: 2022).
        sample_frac: Fração da amostra a carregar (0.0 a 1.0).
            Use valores < 1.0 para desenvolvimento rápido.

    Returns:
        DataFrame com as colunas de interesse dos microdados do ENEM.

    Raises:
        FileNotFoundError: Se não houver arquivo .zip do ENEM em data/raw/enem/.
    """
    enem_dir = RAW_DATA_PATH / "enem"
    zip_files = list(enem_dir.glob(f"*{year}*.zip"))

    if not zip_files:
        raise FileNotFoundError(
            f"Nenhum arquivo zip encontrado em {enem_dir} para o ano {year}. "
            "Baixe os microdados em: https://www.gov.br/inep/pt-br/acesso-a-informacao/"
            "dados-abertos/microdados/enem"
        )

    zip_path = zip_files[0]
    logger.info("Carregando microdados ENEM %d de %s...", year, zip_path.name)

    csv_path = _find_csv_inside_zip(zip_path)

    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(csv_path) as f:
            df = pd.read_csv(
                f,
                sep=";",
                encoding="latin-1",
                usecols=ENEM_COLUMNS_OF_INTEREST,
                low_memory=False,
            )

    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=42)
        logger.info("Amostra de %.0f%% carregada: %d linhas.", sample_frac * 100, len(df))
    else:
        logger.info("Dataset completo carregado: %d linhas.", len(df))

    return df.reset_index(drop=True)


def _find_csv_inside_zip(zip_path: Path) -> str:
    """Retorna o caminho interno do CSV de microdados dentro do zip.

    Args:
        zip_path: Caminho para o arquivo .zip dos microdados.

    Returns:
        Caminho interno do arquivo CSV encontrado.

    Raises:
        FileNotFoundError: Se nenhum arquivo .csv ou .CSV for encontrado no zip.
    """
    with zipfile.ZipFile(zip_path) as zf:
        csv_files = [f for f in zf.namelist() if f.upper().endswith(".CSV")]

    if not csv_files:
        raise FileNotFoundError(f"Nenhum arquivo CSV encontrado dentro de {zip_path.name}.")

    # O maior CSV é o arquivo de microdados principal
    with zipfile.ZipFile(zip_path) as zf:
        csv_files.sort(key=lambda f: zf.getinfo(f).file_size, reverse=True)

    logger.debug("CSV selecionado dentro do zip: %s", csv_files[0])
    return csv_files[0]
