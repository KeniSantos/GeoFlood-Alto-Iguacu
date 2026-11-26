import xarray as xr
import rioxarray
import numpy as np
import gc
import dask

def gerar_precipitacao_media(bbox: tuple[float, float, float, float], url: str, path: str) -> None:

    minx, miny, maxx, maxy = bbox
    margem = 0.05
    
    ds = xr.open_dataset(
        url,
        engine="zarr",
        chunks={},
        zarr_format=3,
    )
    try:
        lon_min, lon_max = minx - margem, maxx + margem
        if float(ds.longitude.max()) > 180:
            lon_min, lon_max = lon_min % 360, lon_max % 360

        lat_min, lat_max = miny - margem, maxy + margem

        lat = ds.latitude.values
        lon = ds.longitude.values

        lat_slice = slice(lat_max, lat_min) if lat[0] > lat[-1] else slice(lat_min, lat_max)
        lon_slice = slice(lon_max, lon_min) if lon[0] > lon[-1] else slice(lon_min, lon_max)

        tp_sub = (
            ds.tp.sel(
                latitude=lat_slice,
                longitude=lon_slice,
                valid_time=slice("2023-01-01", "2025-12-31"),
            )
        )

        # Resultado geral do período: acumulado total (mm)
        with dask.config.set(scheduler="single-threaded"):
            acumulado_anual = (
                tp_sub.groupby("valid_time.year")
                .sum("valid_time", skipna=True)
                * 1000.0
            )
            geral = acumulado_anual.mean("year", skipna=True).astype("float32").compute()

        mapa = (
            geral.rename({"longitude": "x", "latitude": "y"})
            .rio.write_crs("EPSG:4326")
        )

        mapa_31982 = mapa.rio.reproject("EPSG:31982", resampling=1)

        mapa_31982.rio.to_raster(
            path,
            dtype="float32",
            compress="LZW",
        )

    finally:
        ds.close()
        gc.collect()
