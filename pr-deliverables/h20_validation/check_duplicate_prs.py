import http.client
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

REPO = "vllm-project/vllm"
QUERIES = [
    "suffix splice",
    "splice suffix",
    "DFlash suffix",
    "hybrid suffix decoding",
    "cross-request speculative",
    "suffix corpus",
    "suffix automaton",
    "DFlash2 splice",
]
KNOWN = [
    76995,
    60615,
    73616,
    72115,
    71053,
    66658,
    66776,
    52097,
    72422,
    76903,
    74201,
    73223,
    25784,
    24344,
    9522,
]
OUTPUT = Path("/mnt/c/LLM/hybrid_spec/pr-deliverables/DUPLICATE_CHECK_2026-12-28.json")


def get(url):
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "vllm-suffix-splice-duplicate-review",
        },
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.load(response)
        except (
            urllib.error.URLError,
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            TimeoutError,
        ):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


result = {
    "checked_at": datetime.now(UTC).isoformat(),
    "queries": {},
    "known": {},
}
if "--resume" in sys.argv and OUTPUT.exists():
    result = json.loads(OUTPUT.read_text())
    result["checked_at"] = datetime.now(UTC).isoformat()
for query in QUERIES:
    if query in result["queries"]:
        continue
    params = urllib.parse.urlencode(
        {
            "q": f"repo:{REPO} is:pr {query}",
            "sort": "updated",
            "order": "desc",
            "per_page": 50,
        }
    )
    data = get(f"https://api.github.com/search/issues?{params}")
    result["queries"][query] = {
        "total_count": data["total_count"],
        "items": [
            {
                "number": item["number"],
                "title": item["title"],
                "state": item["state"],
                "updated_at": item["updated_at"],
                "url": item["html_url"],
            }
            for item in data["items"]
        ],
    }
    print(f"QUERY {query}: {data['total_count']}", flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    time.sleep(2)
for number in KNOWN:
    if str(number) in result["known"]:
        continue
    data = get(f"https://api.github.com/repos/{REPO}/pulls/{number}")
    result["known"][str(number)] = {
        "number": number,
        "title": data["title"],
        "state": data["state"],
        "merged": data["merged"],
        "merged_at": data["merged_at"],
        "updated_at": data["updated_at"],
        "url": data["html_url"],
    }
    print(
        f"PR {number}: {data['state']} merged={data['merged']} updated={data['updated_at']} {data['title']}",
        flush=True,
    )
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
