import numpy as np
import rioxarray
import geopandas as gpd
from shapely.geometry import box
import gc

def gerar_slope(bbox: tuple[float, float, float, float], path_dem_1_4: str, path: str) -> None:
    dem_utm = rioxarray.open_rasterio(path_dem_1_4, masked=True).squeeze(drop=True)

    # 2. Resolução espacial em X e Y (em metros)
    res_x, res_y = dem_utm.rio.resolution()
    dx = abs(res_x)
    dy = abs(res_y)

    # 3. Gradiente espacial (dz/dy, dz/dx) -> slope em graus
    elev = np.asarray(dem_utm.values, dtype=np.float64)
    gy, gx = np.gradient(elev, dy, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)

    # Preserva NaNs da elevação
    slope_deg[~np.isfinite(elev)] = np.nan

    # 4. Monta o DataArray na mesma grade do dem_utm
    slope_da = dem_utm.copy(data=slope_deg)
    slope_da.name = "slope"
    slope_da = slope_da.rio.write_nodata(np.nan, encoded=True)

    utm_crs = dem_utm.rio.crs

    minx_f, miny_f, maxx_f, maxy_f = (
        gpd.GeoSeries([box(*bbox)], crs="EPSG:4326")
        .to_crs(utm_crs)
        .total_bounds
    )

    slope_recortado = slope_da.rio.clip_box(
        minx=minx_f,
        miny=miny_f,
        maxx=maxx_f,
        maxy=maxy_f,
    )

    slope_recortado.rio.to_raster(
        path,
        dtype="float32",
        nodata=np.nan,
        compress="LZW",
    )

    dem_utm.close()
    slope_recortado.close()
    del dem_utm
    gc.collect()