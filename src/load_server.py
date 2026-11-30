from pathlib import Path
from livereload import Server

ROOT = Path(__file__).resolve().parent

server = Server()
server.watch(str(ROOT / "docs" / "index.html"))
server.watch(str(ROOT / "saida_modelo" / "*"))

server.serve(
    root=str(ROOT),
    open_url_delay=0.5,
    default_filename="docs/index.html",
)