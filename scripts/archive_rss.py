"""每天把 RSS 新聞存檔，供日後滾動回測的一致性檢查使用。

RSS 只保留最新的幾十則，沒有歷史資料，所以要定期存下來。
每次執行會抓所有來源的全部項目，和已存檔案比對連結，只把新文章寫進
data/rss_archive/YYYY-MM-DD.json（UTC 日期）。只用 Python 內建套件。

用法：python scripts/archive_rss.py [--out data/rss_archive]
"""
import argparse
import html
import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

# 與 main.py 的 NEWS_SOURCES 相同
SOURCES = {
    "Federal_Reserve": "https://www.federalreserve.gov/feeds/press_monetary.xml",
    "CNBC_Markets": "https://www.cnbc.com/id/10000664/device/rss/rss.html",
    "WSJ_Tech": "https://feeds.content.dowjones.io/public/rss/RSSWSJD",
}
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; rss-archiver)"}


def clean(text: str) -> str:
    text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", text or "", flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def get(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def full_text(url: str) -> str:
    """與 core/clawer.py 相同的做法：取所有 <p> 段落。付費牆網站通常只拿得到片段。"""
    try:
        page = get(url, 15).decode("utf-8", errors="ignore")
    except Exception:
        return ""
    paras = re.findall(r"<p[^>]*>(.*?)</p>", page, re.I | re.S)
    return clean(" ".join(paras))


def to_iso(raw: str) -> str | None:
    try:
        return parsedate_to_datetime(raw).astimezone(timezone.utc).isoformat()
    except Exception:
        return None


def fetch_source(name: str, url: str, seen: set[str]) -> list[dict]:
    root = ET.fromstring(get(url, 30))
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = []
    for item in root.findall("./channel/item"):
        link = (item.findtext("link") or "").strip()
        if not link or link in seen:
            continue
        seen.add(link)
        pub_raw = (item.findtext("pubDate") or "").strip()
        summary = clean(item.findtext("description") or "")
        body = full_text(link)
        out.append({
            "source": name,
            "title": clean(item.findtext("title") or ""),
            "link": link,
            "published_raw": pub_raw,
            "published_utc": to_iso(pub_raw),
            "fetched_utc": fetched_at,
            "summary": summary,
            "content": body or summary,
            "content_is_summary": not body,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/rss_archive")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    for f in out_dir.glob("*.json"):
        try:
            seen.update(a["link"] for a in json.loads(f.read_text(encoding="utf-8")))
        except Exception as e:
            print(f"略過無法讀取的檔案 {f.name}: {e}")

    today = out_dir / f"{datetime.now(timezone.utc):%Y-%m-%d}.json"
    existing = json.loads(today.read_text(encoding="utf-8")) if today.exists() else []

    new, failed = [], []
    for name, url in SOURCES.items():
        try:
            arts = fetch_source(name, url, seen)
            print(f"[{name}] 新增 {len(arts)} 則")
            new.extend(arts)
        except Exception as e:
            print(f"[{name}] 抓取失敗: {e}")
            failed.append(name)

    if new:
        today.write_text(json.dumps(existing + new, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"寫入 {today}（今日共 {len(existing) + len(new)} 則）")
    else:
        print("沒有新文章")
    # 全部來源都失敗才算失敗，讓 GitHub Actions 顯示紅燈
    return 1 if len(failed) == len(SOURCES) else 0


if __name__ == "__main__":
    sys.exit(main())
