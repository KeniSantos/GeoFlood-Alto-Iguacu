import numpy as np
import rioxarray
import geopandas as gpd
from shapely.geometry import box
import gc

def gerar_elevacao(bbox: tuple[float, float, float, float], path_dem_1_4: str, path: str) -> None:
    dem_utm = rioxarray.open_rasterio(path_dem_1_4, masked=True).squeeze(drop=True)

    # Garante float32 e nodata explícito em NaN
    alt_da = dem_utm.astype(np.float32)
    alt_da.name = "altitude"
    alt_da = alt_da.rio.write_nodata(np.nan, encoded=True)

    utm_crs = dem_utm.rio.crs
    
    minx_f, miny_f, maxx_f, maxy_f = (
        gpd.GeoSeries([box(*bbox)], crs="EPSG:4326")
            .to_crs(utm_crs)
            .total_bounds
    )

    # Recorta na mesma bbox final usada no slope / HAND
    alt_recortada = alt_da.rio.clip_box(
        minx=minx_f,
        miny=miny_f,
        maxx=maxx_f,
        maxy=maxy_f,
    )

    # Salva o GeoTIFF da altitude
    alt_recortada.rio.to_raster(
        path,
        dtype="float32",
        nodata=np.nan,
        compress="LZW",
    )

    dem_utm.close()
    alt_recortada.close()
    del dem_utm
    gc.collect()