from dotenv import load_dotenv
import os
from pathlib import Path
from static_etl.mascara_base import gerar_mascara_base
from static_etl.dem_base_1_4 import gerar_dem
from static_etl.elevation import gerar_elevacao
from static_etl.hand import gerar_hand
from static_etl.slope import gerar_slope
from static_etl.hidrografia import gerar_hidrografia
from static_etl.distancia_rios import gerar_distancia_rios

load_dotenv()

os.environ["AWS_S3_ENDPOINT"] = "eodata.dataspace.copernicus.eu"
os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("ACCESS_KEY_COPERNICUS")
os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("SECRET_KEY_COPERNICUS")
os.environ["AWS_HTTPS"] = "YES"
os.environ["AWS_VIRTUAL_HOSTING"] = "FALSE"
os.environ["GDAL_HTTP_TCP_KEEPALIVE"] = "YES"

PATH = Path(__file__).resolve().parent / "static"

paths = {
    "dem": PATH / "dem_1_4x.tif",
    "elevation": PATH / "elevation.tif",
    "hand_1_4": PATH / "hand_1_4x.tif",
    "hand": PATH / "hand.tif",
    "slope": PATH / "slope.tif",
    "distancia_rios": PATH / "distancia_rios.tif",
    "mascara": {
        "path": PATH / "mascara_base.gpkg",
        "driver": "GPKG"
    },
    "hidrografia": {
        "path": PATH / "hidrografia.gpkg",
        "driver": "GPKG"
    }
}

url_stac = "https://stac.dataspace.copernicus.eu/v1/"
collection_dem = "cop-dem-glo-30-dged-cog"

print("Gerando mascara base")
bbox = gerar_mascara_base(paths["mascara"]["path"], paths["mascara"]["driver"])

print(bbox)

print("Gerando dem base")
gerar_dem(bbox, url_stac, collection_dem, paths["dem"])

print("Gerando elevation")
gerar_elevacao(bbox, paths["dem"], paths["elevation"])

print("Gerando hand")
gerar_hand(bbox, paths["hand_1_4"], paths["hand"], str(paths["dem"]))

print("Gerando slope")
gerar_slope(bbox, str(paths["dem"]), paths["slope"])

# print("Gerando hidrografia")
# gerar_hidrografia(bbox, paths["hidrografia"]["path"], paths["hidrografia"]["driver"])

# print("Gerando distancia rios")
# gerar_distancia_rios(bbox, paths["hidrografia"]["path"], str(paths["dem"]), paths["distancia_rios"])