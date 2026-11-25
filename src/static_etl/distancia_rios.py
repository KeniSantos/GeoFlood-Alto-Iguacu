import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
import rioxarray
from scipy.ndimage import distance_transform_edt
import gc
from shapely.geometry import box

def gerar_distancia_rios(bbox: tuple[float, float, float, float], hidrografia_path: str, dem_path: str, path: str) -> None:
    canais = gpd.read_file(hidrografia_path)
    ref = rioxarray.open_rasterio(dem_path, masked=True).squeeze(drop=True)

    if canais.crs != ref.rio.crs:
        canais = canais.to_crs(ref.rio.crs)

    # 2. Rasteriza canais e calcula distância em metros
    res_x, _ = ref.rio.resolution()
    shapes = ((g, 1) for g in canais.geometry if g is not None and not g.is_empty)

    canal_mask = rasterize(
        shapes=shapes,
        out_shape=ref.shape,
        transform=ref.rio.transform(),
        fill=0,
        dtype=np.uint8,
    )

    ref_np = np.asarray(ref.values, dtype=np.float32)
    dist_m = (distance_transform_edt(canal_mask == 0) * abs(res_x)).astype(
        np.float32
    )
    dist_m[~np.isfinite(ref_np)] = np.nan

    minx, miny, maxx, maxy = (
        gpd.GeoSeries([box(*bbox)], crs="EPSG:4326")
        .to_crs(ref.rio.crs)
        .total_bounds
    )

    dist_recortado = (
        ref.copy(data=dist_m)
        .rio.write_nodata(np.nan, encoded=True)
        .rio.clip_box(minx=minx, miny=miny, maxx=maxx, maxy=maxy)
    )

    dist_recortado.rio.to_raster(
        path,
        dtype="float32",
        nodata=np.nan,
        compress="LZW",
    )

    ref.close()
    dist_recortado.close()
    del canais, ref, canal_mask, ref_np, dist_m, dist_recortado
    gc.collect()