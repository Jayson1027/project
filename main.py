from core.data_pipeline import ETFDataPipeline
from core.clawer import FinancialNewsCrawler
import asyncio
import datetime

from dotenv import load_dotenv

load_dotenv()  # Wikipedia 與 SEC 需要 .env 的 SEC_CONTACT_EMAIL（附在 User-Agent 作為聯絡方式）

# 只用條款允許自動抓取並交給 AI 分析的來源（WSJ、CNBC 的條款禁止，已移除）
NEWS_SOURCES = {
    # 1. 聯準會貨幣政策新聞稿與官員演講（公有領域，註明出自 Federal Reserve Board）
    "Federal_Reserve": {
        "type": "rss",
        "url": "https://www.federalreserve.gov/feeds/press_monetary.xml",
        "full_text": True,
        # 會議紀錄的發布公告只有「紀錄已公布」一段話，紀錄全文由 Qdrant 提供
        "skip_title_prefixes": ["Minutes of the Federal Open Market Committee"],
    },
    "Fed_Speeches": {
        "type": "rss",
        "url": "https://www.federalreserve.gov/feeds/speeches.xml",
        "full_text": True,
    },
    # 2. BEA 經濟數據發布：GDP、PCE 物價、個人所得等（公有領域，註明出自 BEA）
    "BEA_Releases": {
        "type": "rss",
        "url": "https://apps.bea.gov/rss/rss.xml",
        "full_text": False,
        # 約每一兩週才發布一次，7 天窗常抓不到。個人所得與支出、GDP 每月發布，
        # 遇假期可能相隔 36 天（2026/12/23 → 2027/1/28），所以用 45 天；每次最多讀最新 5 則
        "days": 45,
    },
    # 3. Wikipedia 每日時事（CC BY-SA 4.0，附頁面網址註明出處）
    #    Business and economy 對應大盤、Science and technology 對應科技股，
    #    Armed conflicts and attacks 與 International relations 對應黃金的地緣政治避險需求
    "Wikipedia_Current_Events": {
        "type": "wikipedia_current_events",
        "categories": [
            "Business and economy",
            "Science and technology",
            "Armed conflicts and attacks",
            "International relations",
        ],
        "days": 7,
    },
    # 4. QQQ 前八大持股最近一季的財報新聞稿（SEC EDGAR 公開申報文件；需在 .env 設定 SEC_CONTACT_EMAIL）
    #    財報一季才一次，所以時間窗用 100 天，不受一般新聞 7 天的限制
    "SEC_Earnings": {
        "type": "sec_earnings",
        "tickers": ["NVDA", "MSFT", "AAPL", "AMZN", "GOOGL", "META", "AVGO", "TSLA"],
        "days": 100,
        "max_chars": 2500,
    },
}

TARGET_ASSETS = ["SPY", "QQQ", "TLT", "GLD"]

def main():
    target_assets=TARGET_ASSETS
    today=datetime.date.today()
    one_week_ago=today-datetime.timedelta(days=7)

    start_date=one_week_ago.strftime('%Y-%m-%d')
    end_date=today.strftime('%Y-%m-%d')
    print(f"{start_date}->{end_date}")

    pipeline=ETFDataPipeline(asset=target_assets,start_date=start_date,end_date=end_date)
    price=pipeline.fetch_data()

    print(price)


    crawler = FinancialNewsCrawler(
        sources=NEWS_SOURCES, 
        interval_seconds=300, 
        output_file="data/news.txt"
    )
    
    try:
        asyncio.run(crawler.start_polling())
    except KeyboardInterrupt:
        # 中斷指令:終端機按下Ctrl+C
        print("\n新聞監控已手動停止。")




if __name__ == "__main__":
    main()
