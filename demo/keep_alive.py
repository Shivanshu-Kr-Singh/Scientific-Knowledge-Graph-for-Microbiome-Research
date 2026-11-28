"""
demo/keep_alive.py
------------------
Keeps the public demo awake. Run on a schedule by
.github/workflows/keep-demo-alive.yml.

1. Neo4j Aura Free pauses after a few days without activity. This runs a
   trivial read query (RETURN 1) so the database counts as active.
2. Streamlit Community Cloud puts an app to sleep after a period without
   visitors, and a plain HTTP request does not count (the app talks over a
   websocket). This opens the app in a headless browser, clicks the "wake up"
   button if the app is asleep, and waits for the page to render.

Environment variables:
    APP_URL         Streamlit app URL, e.g. https://microbiome-kg.streamlit.app
    NEO4J_URI       optional; the Neo4j check is skipped when unset
    NEO4J_USER      default: neo4j
    NEO4J_PASSWORD
    NEO4J_DATABASE  optional

Exit code is non-zero if a configured check fails, so the workflow shows red.
"""

import os
import sys


def ping_neo4j() -> bool:
    uri = os.getenv("NEO4J_URI", "").strip()
    if not uri:
        print("[neo4j] NEO4J_URI not set, skipping.")
        return True
    from neo4j import GraphDatabase

    kwargs = {}
    if os.getenv("NEO4J_DATABASE"):
        kwargs["database"] = os.environ["NEO4J_DATABASE"]
    try:
        with GraphDatabase.driver(
            uri,
            auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "")),
            **kwargs,
        ) as driver:
            driver.verify_connectivity()
            with driver.session() as session:
                value = session.run("RETURN 1 AS ok").single()["ok"]
        print(f"[neo4j] OK (RETURN 1 -> {value})")
        return True
    except Exception as exc:  # report any connection/auth/paused-instance error
        print(f"[neo4j] FAILED: {exc}")
        return False


def ping_app() -> bool:
    url = os.getenv("APP_URL", "").strip()
    if not url:
        print("[app] APP_URL not set, skipping.")
        return True
    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=60_000)

            # A sleeping app shows a "Yes, get this app back up!" button.
            wake = page.get_by_role("button", name="Yes, get this app back up!")
            try:
                wake.wait_for(state="visible", timeout=8_000)
                print("[app] App was asleep, clicking wake-up button.")
                wake.click()
            except Exception:
                pass  # not asleep

            # The rendered app lives in an iframe on Streamlit Cloud; check the
            # whole page text for the app title, with a generous wait for startup.
            page.wait_for_function(
                """() => {
                    const texts = [document.body.innerText];
                    for (const f of document.querySelectorAll('iframe')) {
                        try { texts.push(f.contentDocument.body.innerText); } catch (e) {}
                    }
                    return texts.join(' ').includes('Knowledge Graph');
                }""",
                timeout=180_000,
            )
            print("[app] OK (page rendered)")
            browser.close()
        return True
    except Exception as exc:
        print(f"[app] FAILED: {exc}")
        return False


if __name__ == "__main__":
    results = [ping_neo4j(), ping_app()]
    sys.exit(0 if all(results) else 1)
