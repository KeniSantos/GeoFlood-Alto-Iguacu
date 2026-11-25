from pystac_client import Client
import rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer
import numpy as np
from shapely.ops import transform
from shapely.geometry import box
from shapely.affinity import scale
import xarray as xr
from rasterio.enums import Resampling
import rioxarray

def gerar_dem(bbox: tuple[float, float, float, float], url_stac: str, collection_dem: str, path: str) -> None:
    client = Client.open(url_stac)
    collection = client.get_collection(collection_dem)

    search = client.search(
        bbox=bbox,
        collections=[collection.id]
    )

    items = list(search.items())

    dem_path = items[0].assets['data'].href

    with rasterio.open(dem_path) as dem:
        transformer = Transformer.from_crs(
            "EPSG:4326",
            dem.crs,
            always_xy=True
        )

        bbox_geom = box(*bbox)
        bbox_transformed = transform(transformer.transform, bbox_geom)

        # Aumenta a BBOX em 1.4x para abranger toda a bacia e evitar medições incorretas de slope e HAND
        # o recorte correto é realizado posteriormente.
        bbox_exp = scale(bbox_transformed, xfact=1.4, yfact=1.4, origin="center")

        minx, miny, maxx, maxy = bbox_exp.bounds

        window = from_bounds(minx, miny, maxx, maxy, dem.transform).round_offsets().round_lengths()
        win_transform = dem.window_transform(window)
        dem_final = dem.read(1, window=window, masked=True)
        dem_crs = dem.crs

    salvar_dem(win_transform, dem_final, dem_crs, path)


def salvar_dem(win_transform: any, dem_final: any, dem_crs: any, path: str):
    rows, cols = dem_final.shape

    xs = win_transform.c + (np.arange(cols) + 0.5) * win_transform.a
    ys = win_transform.f + (np.arange(rows) + 0.5) * win_transform.e

    dem_da = xr.DataArray(
        np.ma.filled(dem_final, np.nan),
        dims=("y", "x"),
        coords={"y": ys, "x": xs},
        name="elevation"
    ).rio.write_crs(dem_crs)

    utm_crs = dem_da.rio.estimate_utm_crs()
    dem_utm = dem_da.rio.reproject(utm_crs, resampling=Resampling.bilinear)
    dem_utm = dem_utm.rio.write_nodata(np.nan, encoded=True)

    dem_utm.rio.to_raster(path, dtype="float32", nodata=np.nan, compress="LZW")