"""Run the check notebook through a live Jupyter Server kernel."""
import json
from pathlib import Path
from urllib.request import Request, urlopen

from jupyter_client import BlockingKernelClient
from jupyter_core.paths import jupyter_runtime_dir
from jupyter_server.serverapp import list_running_servers

server = next(list_running_servers())
path = "notebooks/00_check.ipynb"


def sessions(payload=None):
    request = Request(
        "http://127.0.0.1:8888/api/sessions",
        data=json.dumps(payload).encode() if payload else None,
        headers={"Authorization": "token " + server["token"], "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        return json.load(response)


session = next((s for s in sessions() if s["path"] == path), None)
if session is None:
    session = sessions(dict(path=path, name="00_check.ipynb", type="notebook", kernel={"name": "python3"}))

connection = Path(jupyter_runtime_dir()) / f"kernel-{session['kernel']['id']}.json"
client = BlockingKernelClient(connection_file=str(connection))
client.load_connection_file()
client.start_channels()
try:
    client.wait_for_ready(timeout=60)
    for cell in json.loads(Path(path).read_text())["cells"]:
        if cell["cell_type"] == "code":
            result = client.execute_interactive("".join(cell["source"]), timeout=120)
            if result["content"]["status"] != "ok":
                raise SystemExit("Notebook check failed")
finally:
    client.stop_channels()
