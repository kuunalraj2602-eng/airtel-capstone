import sys
import os
sys.path.insert(0, os.path.abspath("libs"))

import json
import time
import requests
from mock_api import MockTicketAPI

def fetch_all_tickets():
    api = MockTicketAPI()
    headers = {"Authorization": "Bearer demo-key"}

    all_tickets = []
    seen_ids = set()
    page = 1
    per_page = 100

    while True:
        success = False
        for attempt in range(5):
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
                if resp.status_code == 200:
                    tickets = resp.json()
                    for t in tickets:
                        tid = t["ticket_id"]
                        if tid not in seen_ids:
                            seen_ids.add(tid)
                            all_tickets.append(t)
                    success = True
                    break
                elif resp.status_code == 429:
                    wait_time = int(resp.headers.get("Retry-After", 2))
                    print(f"Page {page}: Rate limited (429). Waiting {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise RuntimeError(f"HTTP {resp.status_code}")
            except requests.exceptions.Timeout:
                print(f"Page {page}: Request timed out. Retrying (attempt {attempt + 1})...")
                time.sleep(1)

        if not success:
            raise RuntimeError(f"Failed to fetch page {page} after retries.")

        if len(tickets) < per_page:
            break
        page += 1

    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "raw_tickets.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_tickets, f, indent=2)

    print(f"Total unique tickets saved: {len(all_tickets)} -> {out_path}")

if __name__ == "__main__":
    fetch_all_tickets()
