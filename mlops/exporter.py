# Expose model monitoring statistics in Prometheus format

from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

import json

ROOT = Path(__file__).resolve().parents[1]

SUMMARY = ROOT / "reports/metrics/monitoring_summary.json"


class MetricsHandler(BaseHTTPRequestHandler):

    def do_GET(self):

        if self.path != "/metrics":

            self.send_error(404)
            return

        if not SUMMARY.exists():

            self.send_error(
                503,
                "Monitoring pipeline has not generated results"
            )

            return

        with open(SUMMARY) as file:

            summary = json.load(file)

        lines = []

        for key, value in summary.items():

            if isinstance(value, (int, float, bool)):

                name = f"water_{key}"

                lines.extend([
                    f"# TYPE {name} gauge",
                    f"{name} {float(value)}"
                ])

        payload = (
            "\n".join(lines) + "\n"
        ).encode()

        self.send_response(200)

        self.send_header(
            "Content-Type",
            "text/plain; version=0.0.4"
        )

        self.end_headers()

        self.wfile.write(payload)


if __name__ == "__main__":

    server = HTTPServer(
        ("0.0.0.0", 9108),
        MetricsHandler
    )

    print("Monitoring exporter started")

    server.serve_forever()