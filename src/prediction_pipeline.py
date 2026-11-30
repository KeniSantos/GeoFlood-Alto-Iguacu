import json
from pathlib import Path
from scipy.ndimage import binary_closing, binary_opening
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, shapes
from rasterio.vrt import WarpedVRT
from scipy.ndimage import median_filter
from shapely.geometry import Point, shape
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

# Caminhos
BASE_DIR = Path(__file__).parent
PATH = BASE_DIR / "static"
OUT_DIR = BASE_DIR / "saida_modelo"
OUT_DIR.mkdir(exist_ok=True)

# Parâmetros gerais
TARGET_CRS = "EPSG:32722"
WEB_CRS = "EPSG:4326"
SEED = 42
rng = np.random.default_rng(SEED)

# Parâmetros de amostragem e validação
N_PONTOS = 200
BUFFER_INUND_M = 30.0
N_CANDIDATOS = 50_000
HAND_PERCENTIS = (2, 98)
HAND_TOLERANCIA = 1.25
BLOCO_M = 1000.0
N_SPLITS = 5

# Parâmetros de suavização e fatiamento de suscetibilidade
JANELA_MEDIANA = 5
MIN_PIXELS_POLIGONO = 15
LIMIAR_BAIXA = 0.60  # [0.60, 0.70)
LIMIAR_MEDIA = 0.70  # [0.70, 0.80)
LIMIAR_ALTA = 0.80   # >= 0.80

RASTERS = {
    "hand": PATH / "hand.tif",
    "slope": PATH / "slope.tif",
    "elevation": PATH / "elevation.tif",
    "mb_cover": PATH / "mapbiomas_coverage.tif",
}
NUM_COLS = ["hand", "slope", "elevation"]


def limpar_gdf(gdf):
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=TARGET_CRS)
    out = gdf.to_crs(TARGET_CRS).copy()
    out = out[out.geometry.notna() & (~out.geometry.is_empty)].copy()
    out["geometry"] = out.geometry.make_valid()
    out = out[~out.geometry.is_empty].copy()
    return out


def distribuir_n_por_area(areas, n_total):
    areas = np.asarray(areas, dtype=float)
    if len(areas) >= n_total:
        cont = np.zeros(len(areas), dtype=int)
        cont[np.argsort(areas)[::-1][:n_total]] = 1
        return cont
    cont = np.maximum(1, np.round(areas / areas.sum() * n_total)).astype(int)
    while cont.sum() > n_total:
        cont[np.argmax(cont)] -= 1
    while cont.sum() < n_total:
        cont[np.argmax(areas / cont)] += 1
    return cont


def pontos_aleatorios_em_poligono(poly, n, rng):
    minx, miny, maxx, maxy = poly.bounds
    xs, ys = [], []
    tentativas = 0
    while len(xs) < n and tentativas < 200:
        m = max(n * 5, 100)
        x = rng.uniform(minx, maxx, m)
        y = rng.uniform(miny, maxy, m)
        dentro = shapely.contains_xy(poly, x, y)
        xs.extend(x[dentro])
        ys.extend(y[dentro])
        tentativas += 1
    return np.column_stack([xs[:n], ys[:n]])


def amostrar_raster_xy(pontos_xy, caminho_raster):
    with rasterio.open(caminho_raster) as src:
        pts = gpd.GeoSeries([Point(xy) for xy in pontos_xy], crs=TARGET_CRS)
        if src.crs is not None and src.crs != pts.crs:
            pts = pts.to_crs(src.crs)
        coords = [(p.x, p.y) for p in pts]
        out = []
        for v in src.sample(coords, masked=True):
            out.append(np.nan if np.ma.is_masked(v[0]) else float(v[0]))
        vals = np.array(out, dtype="float64")
        if src.nodata is not None:
            vals[np.isclose(vals, src.nodata)] = np.nan
    return vals


def ler_raster_alinhado(caminho, ref, categorico=False):
    resampling = Resampling.nearest if categorico else Resampling.bilinear
    with rasterio.open(caminho) as src:
        with WarpedVRT(
            src,
            crs=ref.crs,
            transform=ref.transform,
            width=ref.width,
            height=ref.height,
            resampling=resampling,
        ) as vrt:
            arr = vrt.read(1, masked=True).astype("float64")
    return arr.filled(np.nan)


# 1. Leitura e recorte da área urbana
mascara = limpar_gdf(gpd.read_file(PATH / "mascara_base.gpkg"))
solos = limpar_gdf(gpd.read_file(PATH / "classes_de_solo_e_ocupacao.gpkg"))
inund = limpar_gdf(gpd.read_file(PATH / "inundacao.gpkg"))

col_urbana = "solo_AREA_URBANA" if "solo_AREA_URBANA" in solos.columns else "AREA_URBANA"
solos_urb = solos[pd.to_numeric(solos[col_urbana], errors="coerce").fillna(0) == 1]

area_urbana_geom = mascara.geometry.union_all().intersection(solos_urb.geometry.union_all()).buffer(0)
if area_urbana_geom.is_empty:
    raise ValueError("Interseção entre mascara_base e área urbana ficou vazia.")
area_urbana = gpd.GeoSeries([area_urbana_geom], crs=TARGET_CRS)

# 2. Amostras positivas (inundação dentro da área urbana, proporcionais à área)
inund = inund.explode(index_parts=False).reset_index(drop=True)
inund_urb = gpd.clip(inund, area_urbana)
inund_urb = (
    inund_urb[~inund_urb.is_empty & inund_urb.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    .explode(index_parts=False)
    .reset_index(drop=True)
)

contagens = distribuir_n_por_area(inund_urb.area.values, N_PONTOS)
pts_inund = np.vstack(
    [pontos_aleatorios_em_poligono(g, n, rng) for g, n in zip(inund_urb.geometry, contagens) if n > 0]
)

# 3. Amostras negativas (fora do buffer da mancha, HAND semelhante + dispersão via KMeans)
hand_inund = amostrar_raster_xy(pts_inund, RASTERS["hand"])
p_lo, p_hi = np.nanpercentile(hand_inund, HAND_PERCENTIS)
hand_min, hand_max = max(0.0, p_lo), p_hi * HAND_TOLERANCIA

mancha_buf = inund_urb.geometry.union_all().buffer(BUFFER_INUND_M)
area_nao_inund = area_urbana_geom.difference(mancha_buf)

minx, miny, maxx, maxy = area_nao_inund.bounds
cx, cy = [], []
while len(cx) < N_CANDIDATOS:
    x = rng.uniform(minx, maxx, N_CANDIDATOS)
    y = rng.uniform(miny, maxy, N_CANDIDATOS)
    ok = shapely.contains_xy(area_nao_inund, x, y)
    cx.extend(x[ok])
    cy.extend(y[ok])
cand_xy = np.column_stack([cx[:N_CANDIDATOS], cy[:N_CANDIDATOS]])

hand_cand = amostrar_raster_xy(cand_xy, RASTERS["hand"])
ok_hand = ~np.isnan(hand_cand) & (hand_cand >= hand_min) & (hand_cand <= hand_max)
cand_xy = cand_xy[ok_hand]
if len(cand_xy) < N_PONTOS:
    raise RuntimeError("Poucos candidatos de não-inundação na faixa de HAND.")

km = KMeans(n_clusters=N_PONTOS, random_state=SEED, n_init=3).fit(cand_xy)
escolhidos = [
    np.where(km.labels_ == k)[0][
        np.argmin(np.hypot(cand_xy[km.labels_ == k, 0] - centro[0], cand_xy[km.labels_ == k, 1] - centro[1]))
    ]
    for k, centro in enumerate(km.cluster_centers_)
]
pts_nao_inund = cand_xy[escolhidos]

# 4. Extração das variáveis nos pontos de treino e na grade urbana
todas_xy = np.vstack([pts_inund, pts_nao_inund])
y_raw = np.concatenate([np.ones(len(pts_inund), dtype=int), np.zeros(len(pts_nao_inund), dtype=int)])

df = pd.DataFrame({"x": todas_xy[:, 0], "y": todas_xy[:, 1], "inundacao": y_raw})
for nome, caminho in RASTERS.items():
    df[nome] = amostrar_raster_xy(todas_xy, caminho)

df = df.dropna(subset=list(RASTERS.keys())).reset_index(drop=True)
df["mb_cover"] = df["mb_cover"].astype(int)

with rasterio.open(RASTERS["hand"]) as ref:
    ref_transform = ref.transform
    ref_shape = (ref.height, ref.width)
    pixel_area_m2 = abs(ref_transform.a * ref_transform.e)
    camadas = {
        "hand": ler_raster_alinhado(RASTERS["hand"], ref),
        "slope": ler_raster_alinhado(RASTERS["slope"], ref),
        "elevation": ler_raster_alinhado(RASTERS["elevation"], ref),
        "mb_cover": ler_raster_alinhado(RASTERS["mb_cover"], ref, categorico=True),
    }
    dentro_urbana = ~geometry_mask(
        area_urbana.to_crs(ref.crs).geometry,
        out_shape=ref_shape,
        transform=ref_transform,
    )

valido = dentro_urbana & np.all([~np.isnan(a) for a in camadas.values()], axis=0)
idx = np.where(valido)

tab = pd.DataFrame({k: v[idx] for k, v in camadas.items()})
tab["mb_cover"] = tab["mb_cover"].astype(int)

# Garante todas as classes do MapBiomas (treino + grade urbana) para evitar warning no Categorical
classes_mb = sorted(set(df["mb_cover"].unique()) | set(tab["mb_cover"].unique()))


def montar_X(num_df, mb_series):
    X_num = num_df[NUM_COLS].copy().reset_index(drop=True)
    mb_cat = pd.Categorical(mb_series.reset_index(drop=True), categories=classes_mb)
    X_oh = pd.get_dummies(mb_cat, prefix="mb", dtype=int)
    return pd.concat([X_num, X_oh], axis=1)


X = montar_X(df, df["mb_cover"])
y = df["inundacao"].to_numpy()
feature_cols = list(X.columns)

# 5. Validação cruzada espacial em blocos
bloco_id = (
    np.floor(df["x"] / BLOCO_M).astype(int).astype(str)
    + "_"
    + np.floor(df["y"] / BLOCO_M).astype(int).astype(str)
)
grupos = pd.factorize(bloco_id)[0]
n_splits = min(N_SPLITS, len(np.unique(grupos)))


def criar_rf():
    return RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=5,
        max_features="sqrt",
        n_jobs=-1,
        random_state=SEED,
    )


oof = np.zeros(len(df))
aucs = []
for tr, te in GroupKFold(n_splits=n_splits).split(X, y, grupos):
    p = criar_rf().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    oof[te] = p
    if len(np.unique(y[te])) == 2:
        aucs.append(roc_auc_score(y[te], p))

y_pred_eval = (oof >= LIMIAR_BAIXA).astype(int)
vn, fp, fn, vp = confusion_matrix(y, y_pred_eval, labels=[0, 1]).ravel()

# 6. Treino final e predição espacial na grade urbana
rf_final = criar_rf().fit(X, y)

preds = [
    rf_final.predict_proba(montar_X(tab.iloc[i : i + 500_000], tab["mb_cover"].iloc[i : i + 500_000]))[:, 1]
    for i in range(0, len(tab), 500_000)
]

prob_bruta = np.full(ref_shape, np.nan, dtype="float32")
prob_bruta[idx] = np.concatenate(preds)

# Suavização por mediana preservando limites externos
mask_val = ~np.isnan(prob_bruta)
prob_suave = median_filter(
    np.where(mask_val, prob_bruta, np.nanmean(prob_bruta)),
    size=JANELA_MEDIANA,
    mode="nearest",
)
prob_suave = np.where(mask_val, prob_suave, np.nan).astype("float32")

# 7. Fatiamento em zonas (baixa, média, alta) e vetorização para GeoJSON (Leaflet)
def limpar_zona(m):
    m = binary_opening(m, structure=np.ones((3, 3)), iterations=1)
    m = binary_closing(m, structure=np.ones((3, 3)), iterations=1)
    return m & mask_val

z_alta = limpar_zona(mask_val & (prob_suave >= LIMIAR_ALTA))
z_media = limpar_zona(mask_val & (prob_suave >= LIMIAR_MEDIA) & (prob_suave < LIMIAR_ALTA)) & (~z_alta)
z_baixa = limpar_zona(mask_val & (prob_suave >= LIMIAR_BAIXA) & (prob_suave < LIMIAR_MEDIA)) & (~z_alta) & (~z_media)

mapa_classes = np.zeros(ref_shape, dtype=np.uint8)
mapa_classes[z_baixa] = 1
mapa_classes[z_media] = 2
mapa_classes[z_alta] = 3

nomes_classe = {1: "baixa", 2: "media", 3: "alta"}
registros = []

for geom_dict, val in shapes(mapa_classes, mask=(mapa_classes > 0), transform=ref_transform):
    cod = int(val)
    geom = shape(geom_dict)
    if geom.area < (MIN_PIXELS_POLIGONO * pixel_area_m2):
        continue

    geom_simp = geom.simplify(5.0, preserve_topology=True)
    if geom_simp.is_empty:
        continue

    m_poly = geometry_mask([geom], out_shape=ref_shape, transform=ref_transform, invert=True)
    vals_poly = prob_suave[m_poly & mask_val]
    if vals_poly.size == 0:
        continue

    registros.append(
        {
            "classe": nomes_classe[cod],
            "nivel": cod,
            "prob_media": round(float(vals_poly.mean()), 3),
            "prob_max": round(float(vals_poly.max()), 3),
            "area_m2": round(float(geom.area), 1),
            "geometry": geom_simp,
        }
    )

if registros:
    gdf_zonas = gpd.GeoDataFrame(registros, crs=TARGET_CRS)
    gdf_zonas.insert(0, "id", range(1, len(gdf_zonas) + 1))
    gdf_zonas.to_crs(WEB_CRS).to_file(OUT_DIR / "susceptibilidade_urbana.geojson", driver="GeoJSON")

area_urbana.to_crs(WEB_CRS).to_file(OUT_DIR / "area_urbana.geojson", driver="GeoJSON")

# 8. Métricas e estatísticas para exibição nos cards/painel do HTML
total_pixels_urb = int(mask_val.sum())
area_urbana_km2 = round(float(area_urbana_geom.area / 1e6), 2)


def stats_zona(mascara_zona):
    px = int(mascara_zona.sum())
    return {
        "area_km2": round(float((px * pixel_area_m2) / 1e6), 3),
        "pct_area_urbana": round(float(px / total_pixels_urb * 100), 2) if total_pixels_urb else 0.0,
    }


importancias = pd.Series(rf_final.feature_importances_, index=feature_cols).sort_values(ascending=False)

resumo_html = {
    "aviso_metodologico": (
        "Mapa indicativo de suscetibilidade relativa baseado em relevo e cobertura do solo "
        "(HAND, elevação, declividade e MapBiomas). Não garante ocorrência de inundação nem "
        "substitui modelagem hidrodinâmica ou sistemas de drenagem."
    ),
    "limiares": {
        "baixa": [LIMIAR_BAIXA, LIMIAR_MEDIA],
        "media": [LIMIAR_MEDIA, LIMIAR_ALTA],
        "alta": [LIMIAR_ALTA, 1.0],
    },
    "area_urbana_total_km2": area_urbana_km2,
    "zonas": {
        "baixa": stats_zona(z_baixa),
        "media": stats_zona(z_media),
        "alta": stats_zona(z_alta),
    },
    "desempenho_modelo": {
        "roc_auc_oof": round(float(roc_auc_score(y, oof)), 3),
        "roc_auc_cv_media": round(float(np.mean(aucs)), 3) if aucs else None,
        "average_precision_oof": round(float(average_precision_score(y, oof)), 3),
        "precision_limiar_baixa": round(float(precision_score(y, y_pred_eval, zero_division=0)), 3),
        "recall_limiar_baixa": round(float(recall_score(y, y_pred_eval, zero_division=0)), 3),
        "f1_limiar_baixa": round(float(f1_score(y, y_pred_eval, zero_division=0)), 3),
        "acuracia_limiar_baixa": round(float(accuracy_score(y, y_pred_eval)), 3),
        "matriz_confusao": {"vn": int(vn), "fp": int(fp), "fn": int(fn), "vp": int(vp)},
        "importancia_variaveis_pct": {k: round(float(v * 100), 1) for k, v in importancias.items()},
    },
    "amostras": {
        "total": int(len(df)),
        "inundacao": int((y == 1).sum()),
        "nao_inundacao": int((y == 0).sum()),
        "hand_mediana_inundacao_m": round(float(df.loc[df["inundacao"] == 1, "hand"].median()), 2),
        "hand_mediana_nao_inundacao_m": round(float(df.loc[df["inundacao"] == 0, "hand"].median()), 2),
    },
}

with open(OUT_DIR / "resumo_suscetibilidade.json", "w", encoding="utf-8") as f:
    json.dump(resumo_html, f, ensure_ascii=False, indent=2)

print("Arquivos gerados em:", OUT_DIR.resolve())