import geobr
import geopandas as gpd
import pandas as pd
from shapely.geometry import Polygon

def gerar_mascara_base(path: str, driver: str)-> tuple[float, float, float, float]:
    bairros_curitiba = geobr.read_neighborhood(code_muni=4106902, year=2022)
    bairros_pinhais  = geobr.read_neighborhood(code_muni=4119152, year=2022)
    bairros_colombo  = geobr.read_neighborhood(code_muni=4105805, year=2022)

    leste_norte_curitiba = [
        'Cajuru', 'Capão da Imbuia', 'Tarumã', 'Jardim das Américas', 'Uberaba',
        'Bairro Alto', 'Atuba', 'Tinguí', 'Bacacheri', 'Boa Vista', 'Santa Cândida',
        'Jardim Social'
    ]

    curitiba_filtrada = bairros_curitiba[bairros_curitiba['name_neighborhood'].isin(leste_norte_curitiba)]

    bairros_estudo = gpd.GeoDataFrame(
        pd.concat([curitiba_filtrada, bairros_pinhais, bairros_colombo], ignore_index=True)
    )

    geom = bairros_estudo.geometry.union_all()

    gdf_mascara = gpd.GeoDataFrame(
        geometry=[Polygon(geom.exterior)],
        crs=bairros_estudo.crs
    )

    gdf_mascara = gdf_mascara.to_crs(epsg=4326)

    gdf_mascara.to_file(path, driver=driver)

    minx, miny, maxx, maxy = gdf_mascara.total_bounds

    return (float(minx), float(miny), float(maxx), float(maxy))