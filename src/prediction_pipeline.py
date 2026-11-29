import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from pathlib import Path
import rasterio
from rasterio.warp import Resampling, reproject
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

PATH = Path(__file__).parent / "static"

TARGET_CRS = "EPSG:32722"
N_PONTOS = 200
BORDA_URBANA_M = 100.0   # recuo interno da borda da área urbana (m)
FOLGA_INUND_M = 50.0     # afastamento mínimo da borda da mancha de inundação (m)
SEED = 42
rng = np.random.default_rng(SEED)


def limpar_gdf(gdf):
    """Reprojeta para EPSG:32722, remove vazias/nulas e corrige geometrias."""
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=TARGET_CRS)
    out = gdf.to_crs(TARGET_CRS).copy()
    out = out[out.geometry.notna() & (~out.geometry.is_empty)].copy()
    out["geometry"] = out.geometry.buffer(0)
    out = out[~out.geometry.is_empty].copy()
    return out


def sortear_pontos(geom, n, rng, max_attempts=150):
    """Sorteia n pontos aleatórios uniformemente dentro de uma geometria em EPSG:32722."""
    if n <= 0 or geom is None or geom.is_empty:
        return gpd.GeoDataFrame(geometry=[], crs=TARGET_CRS)

    minx, miny, maxx, maxy = geom.bounds
    pontos = []
    tentativas = 0

    while len(pontos) < n and tentativas < max_attempts:
        faltam = n - len(pontos)
        lote = max(faltam * 6, 500)
        xs = rng.uniform(minx, maxx, size=lote)
        ys = rng.uniform(miny, maxy, size=lote)

        for x, y in zip(xs, ys):
            p = Point(x, y)
            if geom.contains(p):
                pontos.append(p)
                if len(pontos) == n:
                    break
        tentativas += 1

    return gpd.GeoDataFrame(geometry=pontos, crs=TARGET_CRS)


# 1. Leitura e padronização para EPSG:32722
solo = limpar_gdf(gpd.read_file(PATH / "classes_de_solo_e_ocupacao.gpkg"))
inundacao = limpar_gdf(gpd.read_file(PATH / "inundacao.gpkg"))
mascara_base = limpar_gdf(gpd.read_file(PATH / "mascara_base.gpkg"))

vals_urbana = pd.to_numeric(solo["solo_AREA_URBANA"], errors="coerce").fillna(0)
solo_urbana = limpar_gdf(solo[vals_urbana == 1])

# 2. Recorta a mascara_base apenas para a parte com solo_AREA_URBANA == 1 (remove floresta/fora)
dominio_urbano = limpar_gdf(
    gpd.overlay(mascara_base[["geometry"]], solo_urbana[["geometry"]], how="intersection")
)
geom_urbana = dominio_urbano.geometry.union_all().buffer(0)
if geom_urbana.is_empty:
    raise ValueError("A interseção entre mascara_base e solo_AREA_URBANA == 1 ficou vazia.")

# 3. Inundação apenas dentro da área urbana recortada
inund_urbana = limpar_gdf(
    gpd.overlay(inundacao[["geometry"]], dominio_urbano[["geometry"]], how="intersection")
)
geom_inund_urbana = inund_urbana.geometry.union_all().buffer(0)
if geom_inund_urbana.is_empty:
    raise ValueError("Nenhuma área de inundação encontrada dentro do recorte urbano.")

pts_inund = sortear_pontos(geom_inund_urbana, N_PONTOS, rng)
if len(pts_inund) < N_PONTOS:
    raise RuntimeError(f"Gerou apenas {len(pts_inund)}/{N_PONTOS} pontos de inundação.")
pts_inund["classe_alvo"] = 1
pts_inund["origem_amostra"] = "inundacao_urbana"

# 5. Área de não inundação afastada da borda urbana e fora da inundação
geom_urbana_miolo = geom_urbana.buffer(-BORDA_URBANA_M).buffer(0)
if geom_urbana_miolo.is_empty:
    # Fallback se o recuo for grande demais para alguma parte estreita da malha
    geom_urbana_miolo = geom_urbana

geom_exclusao_inund = geom_inund_urbana.buffer(FOLGA_INUND_M).buffer(0)
geom_nao_inund_miolo = geom_urbana_miolo.difference(geom_exclusao_inund).buffer(0)

# Fallback progressivo caso a faixa interna fique muito apertada para 150 pontos
if geom_nao_inund_miolo.is_empty:
    geom_nao_inund_miolo = geom_urbana.difference(geom_inund_urbana).buffer(0)

pts_nao_inund = sortear_pontos(geom_nao_inund_miolo, N_PONTOS, rng)
if len(pts_nao_inund) < N_PONTOS:
    faltam = N_PONTOS - len(pts_nao_inund)
    geom_apoio = geom_urbana.difference(geom_inund_urbana).buffer(0)
    pts_extra = sortear_pontos(geom_apoio, faltam, rng)
    pts_nao_inund = gpd.GeoDataFrame(
        pd.concat([pts_nao_inund, pts_extra], ignore_index=True),
        crs=TARGET_CRS,
    )

pts_nao_inund = pts_nao_inund.iloc[:N_PONTOS].copy()
pts_nao_inund["classe_alvo"] = 0
pts_nao_inund["origem_amostra"] = "nao_inundacao_urbana_miolo"

# 6. Consolida tudo em EPSG:32722
amostras = gpd.GeoDataFrame(
    pd.concat([pts_inund, pts_nao_inund], ignore_index=True),
    crs=TARGET_CRS,
)

RASTERS = {
    "hand": PATH / "hand.tif",
    "elevation": PATH / "elevation.tif",
    "slope": PATH / "slope.tif",
    "twi": PATH / "twi.tif",
    "spi": PATH / "spi.tif",
}

tabela_pontos = amostras.to_crs(TARGET_CRS).copy()
coords = [(geom.x, geom.y) for geom in tabela_pontos.geometry]

for nome, caminho in RASTERS.items():
    with rasterio.open(caminho) as src:
        vals = []
        for v in src.sample(coords):
            val = float(v[0])
            if src.nodata is not None and np.isclose(val, src.nodata):
                val = np.nan
            elif not np.isfinite(val):
                val = np.nan
            vals.append(val)
        tabela_pontos[nome] = vals

feature_cols = ["hand", "elevation", "slope", "twi", "spi"]
df_ml = tabela_pontos.dropna(subset=feature_cols + ["classe_alvo"]).copy()

