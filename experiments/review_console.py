"""Run local Chrome review on an ephemeral port and close the server afterward."""
from http.server import ThreadingHTTPServer
from pathlib import Path
import subprocess
import threading
from src.demo.server import make_handler, DemoService

if __name__ == "__main__":
    Path("tmp").mkdir(exist_ok=True)
    with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(DemoService())) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            subprocess.run(["node", "experiments/check_demo_chrome.mjs",
                            f"http://127.0.0.1:{server.server_port}/", "results/revision"], check=True)
        finally:
            server.shutdown()
            worker.join()
