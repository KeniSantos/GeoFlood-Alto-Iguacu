from pysheds.grid import Grid
import numpy as np
import rioxarray
import geopandas as gpd
from shapely.geometry import box
from pysheds.sview import Raster, MultiRaster
import gc

def gerar_hand(bbox: tuple[float, float, float, float], path_1_4: str, path: str, path_dem: str) -> None:
    if not hasattr(np, "in1d"):
        np.in1d = np.isin

    grid = Grid.from_raster(path_dem)
    dem_grid = grid.read_raster(path_dem)
    pit_filled_dem = grid.fill_pits(dem_grid)
    flooded_dem = grid.fill_depressions(pit_filled_dem)
    inflated_dem = grid.resolve_flats(flooded_dem)

    # 2. direção de fluxo (D8: 8 direções possíveis por pixel)
    dirmap = (64, 128, 1, 2, 4, 8, 16, 32)
    fdir = grid.flowdir(inflated_dem, dirmap=dirmap)

    # 3. fluxo acumulado
    acc = grid.accumulation(fdir, dirmap=dirmap)

    threshold = 500
    mask = acc > threshold

    hand = grid.compute_hand(
        fdir=fdir,
        dem=inflated_dem,
        mask=mask,
        dirmap=dirmap
    )

    salvar_hand(path_dem, bbox, hand, path)
    salvar_hand_1_4(path_dem, hand, path_1_4)


def salvar_hand(path_dem: str, bbox: tuple[float, float, float, float], hand: Raster | MultiRaster, path: str) -> None:
    dem_ref = rioxarray.open_rasterio(path_dem, masked=True).squeeze(drop=True)
    utm_crs = dem_ref.rio.crs

    bbox_sirgas = "EPSG:4326"
    bbox_final_utm = gpd.GeoSeries([box(*bbox)], crs=bbox_sirgas).to_crs(utm_crs).total_bounds
    minx_f, miny_f, maxx_f, maxy_f = bbox_final_utm

    hand_np = np.asarray(np.ma.filled(hand, np.nan), dtype=np.float32)
    hand_da = dem_ref.copy(data=hand_np)
    hand_da.name = "hand"
    hand_da = hand_da.rio.write_nodata(np.nan, encoded=True)

    hand_recortado = hand_da.rio.clip_box(
        minx=minx_f,
        miny=miny_f,
        maxx=maxx_f,
        maxy=maxy_f,
    )

    hand_recortado.rio.to_raster(
        path,
        dtype="float32",
        nodata=np.nan,
        compress="LZW",
    )

    del hand_da, hand_np, dem_ref
    gc.collect()

def salvar_hand_1_4(path_dem: str, hand: Raster | MultiRaster, path_1_4: str) -> None:
    dem_ref = rioxarray.open_rasterio(path_dem, masked=True).squeeze(drop=True)

    hand_np = np.asarray(np.ma.filled(hand, np.nan), dtype=np.float32)
    hand_da = dem_ref.copy(data=hand_np)
    hand_da.name = "hand"
    hand_da = hand_da.rio.write_nodata(np.nan, encoded=True)

    hand_da.rio.to_raster(
        path_1_4,
        dtype="float32",
        nodata=np.nan,
        compress="LZW",
    )

    del hand_da, hand_np, dem_ref
    gc.collect()