from pathlib import Path
from livereload import Server

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "docs"

server = Server()
server.watch(str(DOCS_DIR / "index.html"))
server.watch(str(DOCS_DIR / "*.json"))
server.watch(str(DOCS_DIR / "*.geojson"))

server.serve(
    root=str(DOCS_DIR),
    default_filename="index.html",
    host="127.0.0.1",
    port=5500,
    open_url_delay=0.5,
)