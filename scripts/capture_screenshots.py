"""Reproduce the README screenshots from a running agentflow server.

    pip install -e ".[dev,screenshots]"
    agentflow serve --port 8800          # in another terminal (empty data dir recommended)
    python scripts/capture_screenshots.py --base-url http://127.0.0.1:8800

Starts two offline runs through the API (one with 35% fault injection, so retries show up in the
timeline), waits for them, and captures the run viewer with Playwright driving the locally
installed Microsoft Edge (no browser download).
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"


def start_run(base: str, chaos: float, seed: int) -> str:
    body = json.dumps(
        {"example": "support-search", "mode": "offline", "chaos": chaos, "seed": seed}
    )
    request = urllib.request.Request(
        f"{base}/api/runs",
        data=body.encode(),
        method="POST",
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        run_id = json.load(response)["run_id"]
    for _ in range(200):
        with urllib.request.urlopen(f"{base}/api/runs/{run_id}") as response:
            if json.load(response)["run"]["status"] != "running":
                return run_id
        time.sleep(0.1)
    raise RuntimeError("run did not finish")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8800")
    parser.add_argument("--channel", default="msedge")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    start_run(args.base_url, chaos=0.0, seed=7)
    chaotic = start_run(args.base_url, chaos=0.35, seed=3)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel)
        page = browser.new_page(viewport={"width": 1440, "height": 1100})
        page.goto(f"{args.base_url}/?run={chaotic}")
        page.wait_for_selector("#timeline svg")
        page.wait_for_selector(".answer")
        page.screenshot(path=str(OUT / "run-viewer.png"), full_page=True)
        page.locator("#timeline .hit").nth(5).hover()  # second research pass (retries)
        page.wait_for_selector("#tooltip:not([hidden])")
        page.locator("section.card", has=page.locator("#timeline")).screenshot(
            path=str(OUT / "timeline-tooltip.png")
        )

        dark = browser.new_page(viewport={"width": 1440, "height": 1100}, color_scheme="dark")
        dark.goto(f"{args.base_url}/?run={chaotic}")
        dark.wait_for_selector(".answer")
        dark.screenshot(path=str(OUT / "run-viewer-dark.png"))
        browser.close()
    for shot in sorted(OUT.glob("*.png")):
        print(f"saved {shot.relative_to(OUT.parents[1])}")


if __name__ == "__main__":
    main()
