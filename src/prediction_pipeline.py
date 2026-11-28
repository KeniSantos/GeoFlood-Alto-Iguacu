import pandas as pd
import geopandas as gpd
from pathlib import Path
from shapely.geometry import Point
import numpy as np
import rasterio
from shapely.prepared import prep
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
import json

PATH = Path(__file__).resolve().parent / "static"

solos = gpd.read_file(PATH / "classes_de_solo_e_ocupacao.gpkg")
solos = solos.to_crs("EPSG:32722")

inundacao = gpd.read_file(PATH / "inundacao.gpkg")

mascara = gpd.read_file(PATH / "mascara_base.gpkg")
mascara = mascara.to_crs("EPSG:32722")

def sortear_pontos(
    geom_alvo,
    qtd: int,
    dist_min: float = 0.0,
    seed: int | None = None,
    dist_borda: float = 0.0,
    max_tent: int = 200_000,
    coords_existentes=None,
    atributos: dict | None = None,
) -> list[dict]:
    """Sorteia pontos dentro de `geom_alvo` respeitando distância mínima, borda e seed."""
    if qtd <= 0 or geom_alvo is None or geom_alvo.is_empty:
        return []

    geom_util = geom_alvo
    if dist_borda and dist_borda > 0:
        geom_recuada = geom_alvo.buffer(-float(dist_borda))
        if not geom_recuada.is_empty:
            geom_util = geom_recuada

    xmin, ymin, xmax, ymax = geom_util.bounds
    if not np.isfinite([xmin, ymin, xmax, ymax]).all() or xmin >= xmax or ymin >= ymax:
        return []

    rng = np.random.default_rng(seed)
    geom_prep = prep(geom_util)

    coords = (
        np.asarray(coords_existentes, dtype=float).reshape(-1, 2)
        if coords_existentes is not None and len(coords_existentes) > 0
        else np.empty((0, 2), dtype=float)
    )

    novos = []
    tentativas = 0
    dist_min_sq = float(dist_min) ** 2 if dist_min and dist_min > 0 else 0.0

    while len(novos) < qtd and tentativas < max_tent:
        tentativas += 1
        x = float(rng.uniform(xmin, xmax))
        y = float(rng.uniform(ymin, ymax))

        if not geom_prep.contains(Point(x, y)):
            continue

        if dist_min_sq > 0 and len(coords) > 0:
            dx = coords[:, 0] - x
            dy = coords[:, 1] - y
            if np.min(dx * dx + dy * dy) < dist_min_sq:
                continue

        ponto_arr = np.array([[x, y]], dtype=float)
        coords = np.vstack([coords, ponto_arr]) if len(coords) > 0 else ponto_arr

        linha = {"x": x, "y": y}
        if atributos:
            linha.update(atributos)
        novos.append(linha)

    return novos


TOTAL_POS = 200
TOTAL_NEG = 200
DIST = 80
BORDA = 10
FOLGA = 300

SEED_POS = 535
SEED_NEG = 15

arquivo_saida = PATH / "pontos_treinamento.gpkg"

if not arquivo_saida.exists():
    # 1. Positivos (target = 1) dentro da área de inundação
    area_pos = inundacao.geometry.union_all()
    if area_pos.buffer(-BORDA).is_empty is False:
        area_pos = area_pos.buffer(-BORDA)

    linhas_pos = sortear_pontos(
        geom_alvo=area_pos,
        qtd=TOTAL_POS,
        dist_min=DIST,
        seed=SEED_POS,
        atributos={"target": 1},
    )

    # 2. Negativos (target = 0) na área geral tirando a área de inundação (+ folga)
    area_geral = mascara.geometry.union_all()
    zona_exclusao = inundacao.geometry.union_all().buffer(FOLGA)
    area_neg = area_geral.difference(zona_exclusao)

    coords_usadas = [(d["x"], d["y"]) for d in linhas_pos]

    linhas_neg = sortear_pontos(
        geom_alvo=area_neg,
        qtd=TOTAL_NEG,
        dist_min=DIST,
        seed=SEED_NEG,
        coords_existentes=coords_usadas,
        atributos={"target": 0},
    )

    todas_linhas = linhas_pos + linhas_neg
    pontos = gpd.GeoDataFrame(
        pd.DataFrame(todas_linhas),
        geometry=[Point(d["x"], d["y"]) for d in todas_linhas],
        crs=mascara.crs or inundacao.crs,
    )

    pontos.to_file(arquivo_saida, driver="GPKG")
else:
    pontos = gpd.read_file(arquivo_saida)


# Ajustando tabela para treinar o modelo
cols_solo = [
    "solo_AREA_URBANA",
    "solo_ARGISSOLO",
    "solo_CAMBISSOLO",
    "solo_CORPO_DAGUA",
    "solo_LATOSSOLO",
    "solo_ORGANOSSOLO",
]

rasters = {
    "hand": PATH / "hand.tif",
    "slope": PATH / "slope.tif",
    "distancia_rios": PATH / "distancia_rios.tif",
    "elevation": PATH / "elevation.tif",
}

df_treino = pontos.drop(columns="geometry").copy()
coords = [(geom.x, geom.y) for geom in pontos.geometry]

for nome, caminho in rasters.items():
    with rasterio.open(caminho) as src:
        nodata = src.nodata
        valores = []
        for val in src.sample(coords):
            v = float(val[0])
            if nodata is not None and np.isclose(v, nodata):
                v = np.nan
            valores.append(v)

        df_treino[nome] = valores

solo_cols_presentes = [c for c in cols_solo if c in solos.columns]

pts_solo = gpd.sjoin(
    pontos[["geometry"]],
    solos[solo_cols_presentes + ["geometry"]],
    how="left",
    predicate="intersects",
)
pts_solo = pts_solo[~pts_solo.index.duplicated(keep="first")]

for col in solo_cols_presentes:
    df_treino[col] = (
        pd.to_numeric(pts_solo.reindex(df_treino.index)[col], errors="coerce")
        .fillna(0)
        .astype(int)
    )

# Treinando o modelo
features_raster = ["hand", "slope", "distancia_rios", "elevation"]
feature_cols = features_raster + cols_solo

# Garante linhas completas sem NaN/inf nas variáveis e no alvo
df_modelo = (
    df_treino.dropna(subset=feature_cols + ["target"])
    .replace([np.inf, -np.inf], np.nan)
    .dropna(subset=feature_cols + ["target"])
    .reset_index(drop=True)
)

X = df_modelo[feature_cols]
y = df_modelo["target"].astype(int)

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

recalls, precisions, f1s, accs, aucs = [], [], [], [], []
oof_preds = np.zeros(len(df_modelo), dtype=int)
oof_probs = np.zeros(len(df_modelo), dtype=float)

for fold, (idx_treino, idx_val) in enumerate(cv.split(X, y), start=1):
    X_tr, y_tr = X.iloc[idx_treino], y.iloc[idx_treino]
    X_va, y_va = X.iloc[idx_val], y.iloc[idx_val]

    clf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)

    probs_va = clf.predict_proba(X_va)[:, 1]
    preds_va = clf.predict(X_va)

    oof_probs[idx_val] = probs_va
    oof_preds[idx_val] = preds_va

    recalls.append(recall_score(y_va, preds_va, pos_label=1, zero_division=0))
    precisions.append(precision_score(y_va, preds_va, pos_label=1, zero_division=0))
    f1s.append(f1_score(y_va, preds_va, pos_label=1, zero_division=0))
    accs.append(accuracy_score(y_va, preds_va))
    aucs.append(roc_auc_score(y_va, probs_va))

# Modelo final treinado com todos os dados válidos para predição espacial
clf_final = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
clf_final.fit(X, y)
clf = clf_final  # mantém compatibilidade com o restante do pipeline

importancias = [
    {"feature": col, "importancia": round(float(imp), 6)}
    for col, imp in sorted(
        zip(feature_cols, clf_final.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )
]

tn, fp, fn, tp = confusion_matrix(y, oof_preds, labels=[0, 1]).ravel()
auc_oof_geral = float(roc_auc_score(y, oof_probs))

payload_site = {
    "modelo": {
        "algoritmo": "RandomForestClassifier",
        "n_estimators": 300,
        "class_weight": "balanced",
        "n_splits_cv": 10,
        "n_amostras": int(len(df_modelo)),
        "n_positivos": int((y == 1).sum()),
        "n_negativos": int((y == 0).sum()),
        "features": feature_cols,
        "faixas_risco": {
            "atencao_baixa": [0.55, 0.70],
            "atencao_alta": [0.70, 0.80],
            "risco_grave": [0.80, 1.0],
        },
    },
    "metricas_cv": {
        "recall": {"media": round(float(np.mean(recalls)), 4), "dp": round(float(np.std(recalls)), 4)},
        "precision": {"media": round(float(np.mean(precisions)), 4), "dp": round(float(np.std(precisions)), 4)},
        "f1": {"media": round(float(np.mean(f1s)), 4), "dp": round(float(np.std(f1s)), 4)},
        "accuracy": {"media": round(float(np.mean(accs)), 4), "dp": round(float(np.std(accs)), 4)},
        "roc_auc": {"media": round(float(np.mean(aucs)), 4), "dp": round(float(np.std(aucs)), 4)},
    },
    "metricas_oof": {
        "roc_auc": round(auc_oof_geral, 4),
        "accuracy": round(float(accuracy_score(y, oof_preds)), 4),
        "recall_pos": round(float(recall_score(y, oof_preds, pos_label=1, zero_division=0)), 4),
        "precision_pos": round(float(precision_score(y, oof_preds, pos_label=1, zero_division=0)), 4),
        "f1_pos": round(float(f1_score(y, oof_preds, pos_label=1, zero_division=0)), 4),
        "matriz_confusao": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    },
    "importancia_features": importancias,
    "limitacoes": (
        "Modelo bem validado em áreas urbanas e planícies/calhas com registros "
        "históricos, porém com menor lastro empírico em áreas florestadas ou "
        "classes com poucos/nenhum registro de inundação."
    ),
}

caminho_json = PATH / "metricas_modelo.json"
caminho_json.write_text(json.dumps(payload_site, indent=2, ensure_ascii=False), encoding="utf-8")

print(f"Recall (classe 1) médio:    {np.mean(recalls):.3f} +/- {np.std(recalls):.3f}")
print(f"Precision (classe 1) médio: {np.mean(precisions):.3f} +/- {np.std(precisions):.3f}")
print(f"F1 (classe 1) médio:        {np.mean(f1s):.3f} +/- {np.std(f1s):.3f}")
print(f"Accuracy médio:             {np.mean(accs):.3f} +/- {np.std(accs):.3f}")
print(f"ROC AUC médio (OOF geral):  {np.mean(aucs):.3f} +/- {np.std(aucs):.3f} ({auc_oof_geral:.3f})")
print("\nRelatório geral (out-of-fold):")
print(classification_report(y, oof_preds, digits=3))
print(f"\nJSON salvo em: {caminho_json.resolve()}")