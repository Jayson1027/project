"""新聞抓取：只使用條款允許自動抓取、且可交給 AI 分析的來源。

- Fed（聯準會）、BEA（美國經濟分析局）：美國政府著作，屬公有領域，引用時註明出處即可。
- Wikipedia「Current events」每日時事頁：CC BY-SA 4.0 授權，註明出處（附頁面網址）即可使用。
  依維基媒體的規定，User-Agent 要含 "bot" 與聯絡方式，且請求要依序發送、不可平行。
- SEC EDGAR：公司向 SEC 申報的公開文件，可自由複製與散布。SEC 要求 User-Agent 附聯絡 email，
  且每秒最多 10 次請求。

User-Agent 誠實標示為研究用程式，不偽裝成瀏覽器。Wikipedia 與 SEC 要求附聯絡方式，
email 從 .env 的 SEC_CONTACT_EMAIL 讀取（也可用 CONTACT_EMAIL），沒設定就跳過這兩個來源。
"""
import asyncio
import html
import json
import os
import re
import ssl
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

USER_AGENT = "ETF-Allocation-Research-bot/1.0 (academic research project)"


def contact_user_agent() -> str | None:
    """附上聯絡 email 的 User-Agent（Wikipedia 與 SEC 要求）；.env 沒設定 email 時回傳 None。"""
    email = (os.environ.get("CONTACT_EMAIL") or os.environ.get("SEC_CONTACT_EMAIL") or "").strip()
    if not email:
        return None
    return f"ETF-Allocation-Research-bot/1.0 (academic research project; {email})"


WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_PAGE = "https://en.wikipedia.org/wiki/"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/"
SEC_REQUEST_GAP = 0.2  # 秒；遠低於 SEC 每秒 10 次的上限

try:
    # 部分網站（例如 ECB）的憑證鏈需要 certifi 的根憑證才能驗證
    import certifi
    SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CONTEXT = ssl.create_default_context()


def decode_cf_emails(page: str) -> str:
    """還原 Cloudflare 的 email 混淆（畫面上顯示成「[email protected]」）：第一個位元組是 XOR 金鑰。"""
    def decode(m):
        data = bytes.fromhex(m.group(1))
        return "".join(chr(b ^ data[0]) for b in data[1:])
    return re.sub(r'<span class="__cf_email__" data-cfemail="([0-9a-fA-F]+)">.*?</span>', decode, page)


def truncate_text(text: str, max_chars: int) -> str:
    """截到 max_chars 以內，盡量停在換行或句尾，不在字的中間切斷。"""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    for sep in ("\n", ". ", "。", "; "):
        pos = cut.rfind(sep)
        if pos >= max_chars // 2:
            return cut[:pos + len(sep)].rstrip()
    pos = cut.rfind(" ")
    return (cut[:pos] if pos > 0 else cut).rstrip() + "…"


def take_lines(lines: list[str], max_chars: int) -> list[str]:
    """依序取完整的行，直到字數用完；第一行就超過時截斷該行。"""
    taken, used = [], 0
    for line in lines:
        if used + len(line) + 1 > max_chars:
            if not taken:
                taken.append(truncate_text(line, max_chars))
            break
        taken.append(line)
        used += len(line) + 1
    return taken


# 財報新聞稿中與營運結果無關的制式段落
SEC_BOILERPLATE = re.compile(
    r'forward-looking statement|safe harbor|conference call|webcast|investor relations|media contact'
    r'|non-gaap financial measures? (?:is|are|should|as)|reconciliation of|©|all rights reserved',
    re.IGNORECASE,
)
# 檔頭殘留：附件編號、序號、檔名（例如「EX-99.1」「2」「q3fy27pr.htm」「exhibit9914」）
SEC_FILE_HEADER = re.compile(
    r'^(?:EX-99\.\d+(?:\s+\d+\s+\S+\s+EX-99\.\d+\s+\S+)?|Exhibit 99\.\d+|Document|\S+\.html?|\d+|[a-z0-9_-]+)$')
SEC_OUTLOOK_HEAD = re.compile(r'\b(?:outlook|guidance)\b', re.IGNORECASE)
SEC_EXPECTATION = re.compile(r'\b(?:expect|guidance|outlook|anticipat|forecast|project)', re.IGNORECASE)


def _merge_cells(row: str) -> str:
    """財報表格的一列：去掉空格子，把拆成獨立格子的「$」「%」「)」併回數字。"""
    cells = [c.strip() for c in row.split("|")]
    merged, prefix = [], ""
    for c in cells:
        if not c:
            continue
        if c in ("$", "($", "(", "€"):
            prefix += c
            continue
        if merged and not prefix and re.fullmatch(r'[%)]+|pts\)?|bps', c):
            merged[-1] += c
            continue
        merged.append(prefix + c)
        prefix = ""
    return " | ".join(merged)


def sec_html_to_lines(page: str) -> list[str]:
    """把 SEC 附件的 HTML 轉成一行一段；表格每列一行、格子以「|」分隔，並去掉檔頭與制式段落。"""
    page = re.sub(r'<(script|style)[^>]*>.*?</\1>', ' ', page, flags=re.IGNORECASE | re.DOTALL)
    page = re.sub(r'<!--.*?-->', '', page, flags=re.DOTALL)
    page = re.sub(r'\s+', ' ', page)  # 原始碼的換行不代表分段，分段只依標籤判斷
    # 有些公司（例如 Microsoft）在表格格子裡再包 <p>，先拿掉列內的段落標籤，整列才會留在同一行
    page = re.sub(r'<tr[^>]*>.*?</tr>',
                  lambda m: re.sub(r'<(?:/?p|/?div|br)(?:\s[^>]*)?/?>', ' ', m.group(0), flags=re.IGNORECASE),
                  page, flags=re.IGNORECASE | re.DOTALL)
    page = re.sub(r'</t[dh]\s*>', ' | ', page, flags=re.IGNORECASE)
    page = re.sub(r'<br\s*/?>|</(?:p|div|tr|li|h\d|table)\s*>', '\n', page, flags=re.IGNORECASE)
    page = html.unescape(re.sub(r'<[^>]+>', ' ', page)).replace('\xa0', ' ')
    # SEC 檔頭，例如「EX-99.1 2 q3fy27pr.htm EX-99.1 Document」（有時與內文在同一行）
    page = re.sub(r'^\s*EX-99\.\d+\s+\d+\s+\S+\s+EX-99\.\d+\s+\S+\s+', '', page)

    lines = []
    for line in page.split("\n"):
        line = re.sub(r'\s+', ' ', line).strip()
        if "|" in line:
            line = _merge_cells(line)
        line = re.sub(r'\b(?:[A-Z] ){3,}[A-Z]\b', lambda m: m.group(0).replace(" ", ""), line)  # 「S U M M A R Y」
        if not line or SEC_FILE_HEADER.match(line) or SEC_BOILERPLATE.search(line):
            continue
        lines.append(line)
    return lines


def _is_heading(line: str) -> bool:
    return len(line) < 40 and not line.startswith(("•", "-", "(")) and not line.endswith((".", ":", ";")) and "|" not in line


def sec_press_release_text(page: str, max_chars: int, outlook_chars: int) -> str:
    """財報新聞稿摘要：開頭的重點與財務摘要，加上財測（Outlook／Guidance）段落。"""
    lines = sec_html_to_lines(page)
    outlook = _outlook_section(lines)
    if not outlook:
        return "\n".join(take_lines(lines, max_chars))
    start, end = outlook
    outlook_lines = take_lines(lines[start:end], outlook_chars)
    head = take_lines(lines[:start], max_chars - sum(len(line) + 1 for line in outlook_lines) - 3)
    return "\n".join(head + ["……"] + outlook_lines)


def _outlook_section(lines: list[str]) -> tuple[int, int] | None:
    """財測段落的起訖行：以簡短、含 Outlook 或 Guidance 的標題行開始（前幾行的標題不算），
    到內文之後的下一個小標題為止；段落裡沒有「含數字的預期」（例如只寫「財測見電話會議」）就當作沒有財測。"""
    for start, line in enumerate(lines):
        if start <= 3 or len(line) >= 60 or not SEC_OUTLOOK_HEAD.search(line):
            continue
        end, seen_body = len(lines), False
        for i in range(start + 1, len(lines)):
            if _is_heading(lines[i]):
                if seen_body:
                    end = i
                    break
            else:
                seen_body = True
        if any(re.search(r'\d', l) and SEC_EXPECTATION.search(l) for l in lines[start + 1:end]):
            return start, end
    return None


class FinancialNewsCrawler:
    """sources 格式：{來源名稱: 設定}

    RSS 來源：{"type": "rss", "url": ..., "full_text": 是否抓原文（只限公有領域或允許轉用的官方網站）,
              "max_chars": 2500, "skip_title_prefixes": [要略過的標題開頭, ...], "days": 時間窗（選填）}
    Wikipedia 來源：{"type": "wikipedia_current_events", "categories": [分類名稱, ...], "days": 7, "max_chars": 2500}
    SEC 來源：{"type": "sec_earnings", "tickers": [股票代號, ...], "days": 100, "max_chars": 2500, "outlook_chars": 800}
      抓每家公司最近一份 8-K 財報公告（Item 2.02）附件 99.1 的新聞稿：開頭重點與財務摘要，加上財測段落。
    所有內文都截在 max_chars 以內，並盡量停在換行或句尾。
      days 同時寫進每則新聞的 window_days，讓下游用較長的時間窗（財報一季才一次）。
    """

    def __init__(self, sources: dict[str, dict], interval_seconds: int = 300,
                 output_file: str = "news_data.txt", items_per_feed: int = 5):
        self.sources = sources
        self.interval_seconds = interval_seconds
        self.output_file = output_file
        self.items_per_feed = items_per_feed
        self.seen_urls: set[str] = set()
        self.headers = {"User-Agent": USER_AGENT}

    def _get(self, url: str, timeout: float, user_agent: str | None = None) -> bytes:
        headers = {"User-Agent": user_agent} if user_agent else self.headers
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout, context=SSL_CONTEXT) as response:
            return response.read()

    def clean_text(self, raw_text: str) -> str:
        if not raw_text:
            return ""

        text = re.sub(r'<!--.*?-->', '', raw_text, flags=re.DOTALL)  # 先去註解，否則會殘留「-->」
        text = decode_cf_emails(text)
        text = re.sub(r'<[^>]+>', '', text)
        text = html.unescape(text).replace('\xa0', ' ')
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def parse_pub_date(self, raw_date: str) -> datetime | None:
        try:
            return parsedate_to_datetime(raw_date)
        except (TypeError, ValueError):
            return None

    def fetch_full_article_sync(self, url: str) -> str:
        """抓官方網站的原文段落；只用於 full_text=True 的來源。"""
        try:
            html_data = self._get(url, 10.0).decode('utf-8', errors='ignore')
        except Exception:
            return ""
        # 只取正文區塊，避免把網站選單、頁首頁尾當成內文（Fed 用 id="article"，ECB 用 <main>）
        start = re.search(r'id="article"|<article[\s>]|<main[\s>]', html_data, re.IGNORECASE)
        if start:
            html_data = html_data[start.start():]
            end = re.search(r'<footer[\s>]|id="footer"', html_data, re.IGNORECASE)
            if end:
                html_data = html_data[:end.start()]
        # Fed 頁首的「Share」分享選單會被當成段落內容
        html_data = re.sub(r'<a[^>]*title="Share"[^>]*>.*?</a>', '', html_data, flags=re.IGNORECASE | re.DOTALL)
        paragraphs = re.findall(r'<p[^>]*>(.*?)</p>', html_data, re.IGNORECASE | re.DOTALL)
        return self.clean_text(" ".join(paragraphs)) if paragraphs else ""

    def fetch_feed_sync(self, source_name: str, config: dict) -> list[dict]:
        cleaned_articles = []
        try:
            root = ET.fromstring(self._get(config["url"], 15.0))

            for item in root.findall('./channel/item')[:self.items_per_feed]:
                link_elem = item.find('link')
                link = link_elem.text.strip() if (link_elem is not None and link_elem.text) else ""

                if not link or link in self.seen_urls:
                    continue

                title_elem = item.find('title')
                raw_title = title_elem.text.strip() if (title_elem is not None and title_elem.text) else ""

                pub_elem = item.find('pubDate')
                pub_date = pub_elem.text.strip() if (pub_elem is not None and pub_elem.text) else "Unknown"

                clean_title = self.clean_text(raw_title)
                # 例如 Fed 的「Minutes of the FOMC」只是發布公告，紀錄全文已由 Qdrant 提供
                if clean_title.startswith(tuple(config.get("skip_title_prefixes", ()))):
                    self.seen_urls.add(link)
                    continue

                content = self.fetch_full_article_sync(link) if config.get("full_text") else ""
                content = truncate_text(content, config.get("max_chars", 2500))  # 演講全文可達數萬字
                if not content:
                    desc_elem = item.find('description')
                    content = self.clean_text(desc_elem.text if desc_elem is not None else "")

                if clean_title:
                    article = {
                        "source": source_name,
                        "published_at": pub_date,
                        "published_dt": self.parse_pub_date(pub_date),
                        "title": clean_title,
                        "content": content,
                        "url": link,
                    }
                    if config.get("days"):  # 發布頻率低的來源（例如 BEA）用自己的時間窗
                        article["window_days"] = config["days"]
                    cleaned_articles.append(article)

                self.seen_urls.add(link)

        except Exception as e:
            print(f"[{source_name}] 抓取或解析發生錯誤: {e}")

        return cleaned_articles

    @staticmethod
    def _wiki_day_title(day) -> str:
        """Current events 每日頁面的標題，例如 Portal:Current_events/2027_January_1。"""
        months = ["January", "February", "March", "April", "May", "June", "July",
                  "August", "September", "October", "November", "December"]
        return f"Portal:Current_events/{day.year}_{months[day.month - 1]}_{day.day}"

    def _wiki_events(self, block: str) -> list[tuple[tuple[str, ...], str]]:
        """把巢狀清單拆成（主題路徑, 事件）。有子清單的項目是主題（例如 Iran war），最內層才是事件。"""
        events, stack = [], []  # stack 每層：[項目文字, 是否有子清單]
        for token in re.split(r'(<ul[^>]*>|</ul>|<li[^>]*>|</li>)', block):
            if token.startswith("<li"):
                stack.append(["", False])
            elif token == "</li>":
                if not stack:
                    continue
                text, has_children = stack.pop()
                text = self.clean_text(text)
                if text and not has_children:
                    path = tuple(t for t in (self.clean_text(s[0]) for s in stack) if t)
                    events.append((path, text))
            elif token.startswith("<ul"):
                if stack:
                    stack[-1][1] = True
            elif token != "</ul>" and stack and not stack[-1][1]:
                stack[-1][0] += token
        return events

    def _wiki_sections(self, page_html: str, categories: list[str], max_chars: int) -> dict[str, str]:
        """把每日頁面依分類標題（例如 Business and economy）切開。

        同一主題的事件放在「【主題 > 子主題】」之下；去掉每則事件後面的媒體來源連結，例如「(Reuters)」。
        """
        page_html = page_html.split('class="current-events-nav"')[0]
        heads = list(re.finditer(r'<p><b>([^<]+)</b>\s*</p>', page_html))
        sections = {}
        for i, m in enumerate(heads):
            name = m.group(1).strip()
            if name not in categories:
                continue
            end = heads[i + 1].start() if i + 1 < len(heads) else len(page_html)
            block = page_html[m.end():end]
            block = re.sub(r'<a[^>]*class="external text"[^>]*>.*?</a>', '', block, flags=re.DOTALL)
            lines, last_path = [], None
            for path, event in self._wiki_events(block):
                if path != last_path:
                    if path:
                        lines.append(f"【{' > '.join(path)}】")
                    last_path = path
                lines.append(f"- {event}")
            if lines:
                sections[name] = "\n".join(take_lines(lines, max_chars))
        return sections

    def fetch_wikipedia_sync(self, source_name: str, config: dict) -> list[dict]:
        """用 MediaWiki API 依序抓最近幾天的 Current events 每日頁面，只保留指定分類。"""
        user_agent = contact_user_agent()
        if user_agent is None:
            print(f"[{source_name}] 未設定聯絡 email（.env 的 SEC_CONTACT_EMAIL），維基要求 User-Agent 附聯絡方式，略過此來源")
            return []
        categories = config.get("categories", ["Business and economy"])
        today = datetime.now(timezone.utc).date()
        articles = []
        for offset in range(config.get("days", 7)):
            day = today - timedelta(days=offset)
            title = self._wiki_day_title(day)
            params = urllib.parse.urlencode({
                "action": "parse", "page": title, "prop": "text",
                "format": "json", "formatversion": "2", "disablelimitreport": "1",
            })
            try:
                data = json.loads(self._get(f"{WIKIPEDIA_API}?{params}", 20.0, user_agent))
            except Exception as e:
                print(f"[{source_name}] {title} 抓取失敗: {e}")
                continue
            if "error" in data:  # 當天頁面還沒建立
                continue
            page_url = WIKIPEDIA_PAGE + urllib.parse.quote(title)
            dt = datetime(day.year, day.month, day.day, 12, tzinfo=timezone.utc)
            sections = self._wiki_sections(data["parse"]["text"], categories, config.get("max_chars", 2500))
            for category, text in sections.items():
                key = f"{page_url}#{category}"
                if key in self.seen_urls:
                    continue
                articles.append({
                    "source": source_name,
                    "published_at": day.isoformat(),
                    "published_dt": dt,
                    "title": f"{category}（{day.isoformat()}）",
                    "content": f"{text}\n（來源：Wikipedia Current events，CC BY-SA 4.0）",
                    "url": page_url,
                })
                self.seen_urls.add(key)
        return articles

    def _sec_get(self, url: str, user_agent: str) -> bytes:
        time.sleep(SEC_REQUEST_GAP)
        req = urllib.request.Request(url, headers={"User-Agent": user_agent})
        with urllib.request.urlopen(req, timeout=20.0, context=SSL_CONTEXT) as response:
            return response.read()

    @staticmethod
    def _pick_press_release(index_html: str) -> str | None:
        """從申報索引頁的文件表格（檔名、文件類型）找出附件 EX-99.1（財報新聞稿）。

        各公司的檔名沒有固定規則（例如 q3fy27pr.htm、exhibit9914.htm），所以依 SEC 標示的類型判斷；
        沒有 EX-99.1 就退而取第一個 EX-99 附件。
        """
        rows = re.findall(r'<a href="[^"]+">([^<]+)</a></td>\s*<td[^>]*>([^<]*)</td>', index_html)
        exhibits = [(name, doc_type.strip()) for name, doc_type in rows
                    if doc_type.strip().startswith("EX-99") and name.lower().endswith((".htm", ".html"))]
        if not exhibits:
            return None
        exhibits.sort(key=lambda e: 0 if e[1] == "EX-99.1" else 1)
        return exhibits[0][0]

    def fetch_sec_earnings_sync(self, source_name: str, config: dict) -> list[dict]:
        user_agent = contact_user_agent()
        if user_agent is None:
            print(f"[{source_name}] 未設定聯絡 email（.env 的 SEC_CONTACT_EMAIL），SEC 要求 User-Agent 附聯絡 email，略過此來源")
            return []
        days = config.get("days", 100)
        max_chars = config.get("max_chars", 2500)
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)

        try:
            table = json.loads(self._sec_get(SEC_TICKERS_URL, user_agent))
        except Exception as e:
            print(f"[{source_name}] 取得股票代號對照表失敗: {e}")
            return []
        ciks = {row["ticker"]: row["cik_str"] for row in table.values()}

        articles = []
        for ticker in config.get("tickers", []):
            cik = ciks.get(ticker)
            if cik is None:
                print(f"[{source_name}] 找不到 {ticker} 的 CIK")
                continue
            try:
                recent = json.loads(self._sec_get(SEC_SUBMISSIONS_URL.format(cik=cik), user_agent))["filings"]["recent"]
                # 申報依時間由新到舊排列，取第一份 Item 2.02（營運成果）的 8-K
                idx = next(i for i, (form, items) in enumerate(zip(recent["form"], recent["items"]))
                           if form == "8-K" and "2.02" in items.split(","))
            except StopIteration:
                continue
            except Exception as e:
                print(f"[{source_name}] {ticker} 申報清單抓取失敗: {e}")
                continue

            accepted = datetime.fromisoformat(recent["acceptanceDateTime"][idx].replace("Z", "+00:00"))
            if accepted < cutoff:
                continue
            accession = recent["accessionNumber"][idx]
            folder = SEC_ARCHIVES_URL.format(cik=cik, accession=accession.replace("-", ""))
            if folder in self.seen_urls:
                continue
            try:
                index_html = self._sec_get(f"{folder}{accession}-index.htm", user_agent).decode("utf-8", errors="ignore")
                exhibit = self._pick_press_release(index_html)
                if exhibit is None:
                    print(f"[{source_name}] {ticker} 的 8-K 沒有附件 99 新聞稿")
                    continue
                page = self._sec_get(folder + exhibit, user_agent).decode("utf-8", errors="ignore")
            except Exception as e:
                print(f"[{source_name}] {ticker} 財報新聞稿抓取失敗: {e}")
                continue

            text = sec_press_release_text(page, max_chars, config.get("outlook_chars", 800))
            articles.append({
                "source": source_name,
                "published_at": accepted.strftime("%Y-%m-%d %H:%M UTC"),
                "published_dt": accepted,
                "title": f"{ticker} 財報新聞稿（8-K Item 2.02，{recent['filingDate'][idx]}）",
                "content": f"{text}\n（來源：SEC EDGAR，公司向 SEC 申報之公開文件）",
                "url": folder + exhibit,
                "window_days": days,
            })
            self.seen_urls.add(folder)
        return articles

    def _fetch_source(self, source_name: str, config: dict) -> list[dict]:
        if config.get("type") == "wikipedia_current_events":
            return self.fetch_wikipedia_sync(source_name, config)
        if config.get("type") == "sec_earnings":
            return self.fetch_sec_earnings_sync(source_name, config)
        return self.fetch_feed_sync(source_name, config)

    def save_to_txt(self, new_articles: list[dict]):
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        with open(self.output_file, 'a', encoding='utf-8') as f:
            for article in new_articles:
                f.write(f"==================================================\n")
                f.write(f"【抓取時間】: {timestamp}\n")
                f.write(f"【發布時間】: {article['published_at']}\n")
                f.write(f"【媒體來源】: [{article['source']}]\n")
                f.write(f"【新聞標題】: {article['title']}\n")
                f.write(f"【新聞網址】: {article['url']}\n")
                f.write(f"【新聞內文】:\n{article['content']}\n")
                f.write(f"==================================================\n\n")

        print(f"已將 {len(new_articles)} 筆文本以易讀排版寫入 {self.output_file}")

    async def _gather(self) -> list[dict]:
        tasks = [
            asyncio.to_thread(self._fetch_source, source, config)
            for source, config in self.sources.items()
        ]
        results = await asyncio.gather(*tasks)
        return [article for sublist in results for article in sublist]

    async def run_once(self):
        print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 開始抓取與清洗焦點新聞")
        new_articles = await self._gather()

        if not new_articles:
            print("目前沒有新的新聞。")
            return
        self.save_to_txt(new_articles)
        for i, article in enumerate(new_articles[:3], 1):
            print(f"{i}. [{article['source']}] {article['title'][:50]}")

    async def fetch_latest(self) -> list[dict]:
        articles = await self._gather()
        articles.sort(
            key=lambda a: a["published_dt"].timestamp() if a["published_dt"] else 0,
            reverse=True,
        )
        return articles

    async def start_polling(self):
        print(f"非同步爬蟲啟動，每 {self.interval_seconds} 秒抓取並輸出非結構化文字")
        while True:
            await self.run_once()
            await asyncio.sleep(self.interval_seconds)
