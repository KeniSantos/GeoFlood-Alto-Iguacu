import geopandas as gpd
import osmnx as ox
from shapely.geometry import box
from shapely.affinity import scale

def gerar_hidrografia(bbox: tuple[float, float, float, float], path: str, driver: str) -> None:

    bbox_1_4 = scale(box(*bbox), xfact=1.4, yfact=1.4, origin="center").bounds

    tags_agua = {
        "waterway": ["river", "stream", "canal", "ditch", "drain"],
        "natural": "water",
        "landuse": "reservoir",
        "water": ["lake", "pond", "reservoir", "basin"],
    }

    agua_osm = ox.features_from_bbox(
        bbox=bbox,
        tags=tags_agua
    )

    agua_osm = agua_osm[agua_osm.geometry.notna() & ~agua_osm.geometry.is_empty].copy()

    agua_utm = (
        agua_osm.clip(box(*bbox_1_4))
        .pipe(lambda gdf: gdf[~gdf.geometry.is_empty])
        .to_crs("EPSG:32722")
    )
        
    agua_utm.to_file(
        path,
        layer="hidrografia",
        driver=driver,
    )