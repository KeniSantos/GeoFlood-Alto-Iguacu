import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from pathlib import Path
import rasterio
from rasterio.warp import Resampling, reproject
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report
)
from sklearn.model_selection import GroupKFold, cross_val_predict
from rasterio.features import rasterize
import json
from scipy.ndimage import binary_closing, binary_opening, label
from shapely.geometry import shape

PATH = Path(__file__).parent / "static"

TARGET_CRS = "EPSG:32722"
N_PONTOS = 200
BORDA_URBANA_M = 80.0   # recuo interno da borda da área urbana (m)
FOLGA_INUND_M = 80.0     # afastamento mínimo da borda da mancha de inundação (m)
SEED = 100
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

TAM_BLOCO_M = 1000.0
feature_cols = ["hand", "elevation", "slope", "twi", "spi"]

# 1. Blocos espaciais em metros (EPSG:32722) para evitar vazamento espacial
xs = df_ml.geometry.x.to_numpy()
ys = df_ml.geometry.y.to_numpy()

bx = np.floor((xs - xs.min()) / TAM_BLOCO_M).astype(int)
by = np.floor((ys - ys.min()) / TAM_BLOCO_M).astype(int)

df_ml = df_ml.copy()
df_ml["grupo_bloco"] = [f"B_{x}_{y}" for x, y in zip(bx, by)]

X = df_ml[feature_cols]
y = df_ml["classe_alvo"].astype(int)
groups = df_ml["grupo_bloco"]

# 2. Validação cruzada espacial (GroupKFold)
n_splits = min(5, groups.nunique())
gkf = GroupKFold(n_splits=n_splits)

modelo = RandomForestClassifier(
    n_estimators=500,
    random_state=42,
    n_jobs=-1,
)

aucs = []
for fold, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups=groups), start=1):
    modelo.fit(X.iloc[tr_idx], y.iloc[tr_idx])
    probs_te = modelo.predict_proba(X.iloc[te_idx])[:, 1]
    if y.iloc[te_idx].nunique() == 2:
        auc = roc_auc_score(y.iloc[te_idx], probs_te)
        aucs.append(auc)
        print(f"Fold {fold}: ROC-AUC = {auc:.3f} (n_teste={len(te_idx)})")
    else:
        print(f"Fold {fold}: apenas 1 classe no teste (n_teste={len(te_idx)})")

if aucs:
    print(f"\nROC-AUC médio (GroupKFold): {np.mean(aucs):.3f}")

oof_probs = cross_val_predict(
    modelo, X, y, cv=gkf, groups=groups, method="predict_proba"
)[:, 1]
print("\nRelatório geral (out-of-fold, limiar 0.50):")
print(classification_report(y, (oof_probs >= 0.50).astype(int), digits=3))

# 3. Treino final no conjunto completo para gerar o mapa de susceptibilidade
modelo.fit(X, y)

importancias = pd.Series(modelo.feature_importances_, index=feature_cols).sort_values(
    ascending=False
)
print("\nImportância das variáveis:")
for feat, imp in importancias.items():
    print(f"  {feat:<10}: {imp:.4f}")

LIMIAR_EVAL = 0.50
y_true = y.to_numpy().astype(int)
y_pred = (oof_probs >= LIMIAR_EVAL).astype(int)

vn, fp, fn, vp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

metricas_detalhadas = {
    "roc_auc_oof": round(float(roc_auc_score(y_true, oof_probs)), 3),
    "roc_auc_cv_media": round(float(np.mean(aucs)), 3) if aucs else None,
    "roc_auc_cv_dp": round(float(np.std(aucs)), 3) if aucs else None,
    "recall_classe_1": round(float(recall_score(y_true, y_pred, pos_label=1)), 3),
    "precision_classe_1": round(float(precision_score(y_true, y_pred, pos_label=1)), 3),
    "f1_classe_1": round(float(f1_score(y_true, y_pred, pos_label=1)), 3),
    "acuracia_oof": round(float(accuracy_score(y_true, y_pred)), 3),
    "importancia_relativa_pct": {
        feat: round(float(val * 100.0), 1)
        for feat, val in importancias.items()
    },
    "matriz_confusao_oof": {
        "vn": int(vn),
        "fp": int(fp),
        "fn": int(fn),
        "vp": int(vp),
    },
}

out_dir = Path(__file__).parent / "saida_modelo"
out_dir.mkdir(exist_ok=True)

with open(out_dir / "metricas_resumo.json", "w", encoding="utf-8") as f:
    json.dump(metricas_detalhadas, f, ensure_ascii=False, indent=2)


FEATURE_COLS = ["hand", "elevation", "slope", "twi", "spi"]

geom_urbana = dominio_urbano.to_crs(TARGET_CRS).geometry.union_all()

with rasterio.open(RASTERS["hand"]) as src_ref:
    transform_ref = src_ref.transform
    out_shape = (src_ref.height, src_ref.width)

mascara_urbana = rasterize(
    [(geom_urbana, 1)],
    out_shape=out_shape,
    transform=transform_ref,
    fill=0,
    dtype=np.uint8,
).astype(bool)

camadas_urbanas = {}
validos_2d = mascara_urbana.copy()

for col in FEATURE_COLS:
    with rasterio.open(RASTERS[col]) as src:
        arr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            arr = np.where(np.isclose(arr, src.nodata), np.nan, arr)
        arr = np.where(np.isfinite(arr), arr, np.nan)
    arr_urb = np.where(mascara_urbana, arr, np.nan).astype(np.float32)
    camadas_urbanas[col] = arr_urb
    validos_2d &= np.isfinite(arr_urb)

meta_grade = {
    "crs": TARGET_CRS,
    "shape": out_shape,
    "transform": transform_ref,
    "mascara_urbana": mascara_urbana,
    "mascara_valida": validos_2d,
}

out_dir = Path(__file__).parent / "saida_modelo"
out_dir.mkdir(exist_ok=True)

THRESHOLD = 0.50
MIN_PIXELS = 20

# 1. Predição com nomes de colunas para evitar o UserWarning do sklearn
rows_idx, cols_idx = np.where(meta_grade["mascara_valida"])
X_grid = pd.DataFrame(
    {col: camadas_urbanas[col][rows_idx, cols_idx] for col in FEATURE_COLS}
)
probs_validos = modelo.predict_proba(X_grid)[:, 1].astype(np.float32)

prob_raster = np.full(meta_grade["shape"], np.nan, dtype=np.float32)
prob_raster[rows_idx, cols_idx] = probs_validos

# 2. Pós-processamento restrito à grade urbana
mascara_alta = np.isfinite(prob_raster) & (prob_raster >= THRESHOLD)
if "mascara_urbana" in meta_grade:
    mascara_alta = mascara_alta & meta_grade["mascara_urbana"]

limpa = binary_opening(mascara_alta, structure=np.ones((3, 3)), iterations=1)
limpa = binary_closing(limpa, structure=np.ones((2, 2)), iterations=1)
if "mascara_urbana" in meta_grade:
    limpa = limpa & meta_grade["mascara_urbana"]

rotulos, n_grupos = label(limpa, structure=np.ones((3, 3)))
if n_grupos > 0:
    contagens = np.bincount(rotulos.ravel())
    validos_grupos = contagens >= MIN_PIXELS
    validos_grupos[0] = False
    mascara_final = validos_grupos[rotulos]
else:
    mascara_final = np.zeros_like(limpa, dtype=bool)

# 3. Vetorização convertendo dict GeoJSON -> geometria shapely com shape(geom)
geometrias = [
    shape(geom)
    for geom, val in rasterio.features.shapes(
        mascara_final.astype("uint8"),
        mask=mascara_final,
        transform=meta_grade["transform"],
    )
    if val == 1
]

if geometrias:
    gdf_suscep = gpd.GeoDataFrame(
        {"id": range(1, len(geometrias) + 1), "classe": "susceptibilidade_filtrada"},
        geometry=geometrias,
        crs=TARGET_CRS,
    )
    gdf_suscep["geometry"] = gdf_suscep.geometry.simplify(10.0, preserve_topology=True)
    gdf_suscep = gdf_suscep[gdf_suscep.geometry.notna() & (~gdf_suscep.geometry.is_empty)].copy()

    # Calcula prob_max e prob_media de cada polígono para o filtro de limiar no Leaflet
    probs_max = []
    probs_med = []
    for geom in gdf_suscep.geometry:
        mask_poly = rasterio.features.geometry_mask(
            [geom],
            out_shape=prob_raster.shape,
            transform=meta_grade["transform"],
            invert=True,
        )
        vals = prob_raster[mask_poly & np.isfinite(prob_raster)]
        if vals.size > 0:
            probs_max.append(round(float(vals.max()), 3))
            probs_med.append(round(float(vals.mean()), 3))
        else:
            probs_max.append(float(THRESHOLD))
            probs_med.append(float(THRESHOLD))

    gdf_suscep["prob_max"] = probs_max
    gdf_suscep["prob_media"] = probs_med
    gdf_suscep["id"] = range(1, len(gdf_suscep) + 1)

    gdf_suscep.to_crs("EPSG:4326").to_file(
        out_dir / "susceptibilidade_urbana.geojson", driver="GeoJSON"
    )

dominio_urbano.to_crs("EPSG:4326").to_file(
    out_dir / "area_urbana.geojson", driver="GeoJSON"
)

resumo = {
    "crs_modelagem": TARGET_CRS,
    "crs_web": "EPSG:4326",
    "variaveis": FEATURE_COLS,
    "threshold": THRESHOLD,
    "min_pixels": MIN_PIXELS,
    "pixels_area_urbana": int(meta_grade["mascara_urbana"].sum()),
    "pixels_selecionados": int(mascara_final.sum()),
    "nota": "Susceptibilidade relativa (triagem espacial); ocorrência efetiva depende de limiares hidrológicos e de drenagem.",
}

with open(out_dir / "resumo.json", "w", encoding="utf-8") as f:
    json.dump(resumo, f, ensure_ascii=False, indent=2)

print("Salvo em:", out_dir.resolve())