"""Exercise the local demo with real artifacts, using an ephemeral loopback port."""
import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

from src.demo.server import DemoService, SOURCES, make_handler


def main():
    service = DemoService()
    with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(path, payload=None, expected=200, origin=None):
            method = "GET" if payload is None else "POST"
            headers = {} if payload is None else {"Content-Type": "application/json"}
            if origin:
                headers["Origin"] = origin
            with_connection = HTTPConnection("127.0.0.1", server.server_port, timeout=60)
            try:
                with_connection.request(method, path, json.dumps(payload) if payload is not None else None, headers)
                response = with_connection.getresponse()
                raw = response.read()
                assert response.status == expected, (path, response.status, raw[:500])
                return json.loads(raw) if response.getheader("Content-Type") == "application/json" else raw
            finally:
                with_connection.close()

        try:
            assert b"<html" in request("/")
            assert request("/api/health")["status"] == "ok"
            print(json.dumps({"ledger_entries": request("/api/evidence")["experimentCount"]}), flush=True)
            request("/api/analyze", {"csv": "a,a\n1,2"}, expected=400)
            request("/api/analyze", {}, expected=403, origin="https://example.invalid")
            for source in SOURCES:
                for scenario in ("source", "target", "mixture"):
                    result = request("/api/analyze", {"source": source, "scenario": scenario})
                    assert result["scoredRows"] == result["inputRows"] and len(result["windows"]) == 1
                    print(json.dumps({"source": source, "scenario": scenario, "counts": result["counts"]}), flush=True)
                sample = request(f"/api/sample/{source}.csv").decode()
                result = request("/api/analyze", {"source": source, "csv": sample})
                assert result["scoredRows"] > 0 and result["pendingRows"] == 0
                request("/api/analyze", {"source": source, "csv": sample.splitlines()[0]}, expected=400)
                session = request("/api/lifecycle/start", {"source": source})
                request("/api/lifecycle/next", {"id": session["id"], "expectedStage": 7}, expected=400)
                for stage in range(8):
                    session = request("/api/lifecycle/next", {"id": session["id"], "expectedStage": stage})
                    assert session["nextStage"] == stage + 1
                assert session["status"] == "complete"
                print(json.dumps({"source": source, "events": session["events"]}), flush=True)
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
