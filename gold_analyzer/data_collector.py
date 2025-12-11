"""
=============================================================================
📊 ماژول جمع‌آوری داده (Data Collector)
=============================================================================

این ماژول وظیفه جمع‌آوری داده‌های زیر را دارد:
1. قیمت لحظه‌ای طلا از API
2. اخبار مرتبط با طلا از RSS feeds
3. داده‌های تاریخی قیمت

نویسنده: [Your Name]
تاریخ: 2024
=============================================================================
"""

import os
import json
import requests
from datetime import datetime, timedelta
from dotenv import load_dotenv

# بارگذاری متغیرهای محیطی از فایل .env
load_dotenv()


# =============================================================================
# کلاس جمع‌آوری قیمت طلا
# =============================================================================

class GoldDataCollector:
    """
    کلاس اصلی برای دریافت قیمت طلا
    
    روش استفاده:
        collector = GoldDataCollector()
        price = collector.get_gold_price_free()
        print(price['price'])  # قیمت طلا به دلار
    """
    
    def __init__(self):
        """
        سازنده کلاس
        - ایجاد پوشه برای ذخیره داده‌ها
        """
        self.data_dir = "./gold_data"
        os.makedirs(self.data_dir, exist_ok=True)  # اگه پوشه نبود، بساز
    
    
    def get_gold_price_free(self):
        """
        دریافت قیمت طلا از API رایگان gold-api.com
        
        Returns:
            dict: دیکشنری شامل قیمت و اطلاعات
                {
                    "price": 4209.50,      # قیمت به دلار
                    "currency": "USD",
                    "timestamp": "...",     # زمان دریافت
                    "source": "gold-api.com"
                }
            None: در صورت خطا
        """
        try:
            # آدرس API رایگان
            url = "https://api.gold-api.com/price/XAU"
            
            # ارسال درخواست GET با timeout 10 ثانیه
            response = requests.get(url, timeout=10)
            
            # اگه موفق بود (کد 200)
            if response.ok:
                data = response.json()
                
                return {
                    "price": round(data.get('price', 0), 2),
                    "currency": "USD",
                    "timestamp": data.get('updatedAt', datetime.now().isoformat()),
                    "symbol": data.get('symbol', 'XAU'),
                    "name": data.get('name', 'Gold'),
                    "source": "gold-api.com"
                }
            
        except Exception as e:
            print(f"❌ خطا در دریافت قیمت: {e}")
        
        return None
    
    
    def get_gold_price_yfinance(self):
        """
        دریافت قیمت طلا از Yahoo Finance (روش جایگزین)
        
        این تابع از چند ticker مختلف امتحان می‌کنه:
        - XAUUSD=X : قیمت spot طلا/دلار
        - GC=F : فیوچرز طلا
        - GLD : ETF طلا
        
        Returns:
            dict: اطلاعات قیمت
            None: در صورت خطا
        """
        try:
            import yfinance as yf
            
            # لیست ticker های مختلف برای امتحان
            tickers = ["XAUUSD=X", "GC=F", "GLD"]
            
            for ticker_symbol in tickers:
                try:
                    # دریافت داده 5 روز اخیر
                    gold = yf.Ticker(ticker_symbol)
                    hist = gold.history(period="5d")
                    
                    # اگه داده داشت
                    if not hist.empty and len(hist) > 0:
                        latest = hist.iloc[-1]  # آخرین روز
                        prev = hist.iloc[-2] if len(hist) > 1 else hist.iloc[-1]  # روز قبل
                        
                        price = round(latest['Close'], 2)
                        
                        # GLD یه ETF هست، قیمتش با طلا فرق داره
                        if ticker_symbol == "GLD":
                            price = price * 10  # تبدیل تقریبی
                        
                        print(f"✅ قیمت از {ticker_symbol} دریافت شد")
                        
                        return {
                            "price": price,
                            "currency": "USD",
                            "timestamp": datetime.now().isoformat(),
                            "open": round(latest['Open'], 2),
                            "high": round(latest['High'], 2),
                            "low": round(latest['Low'], 2),
                            "volume": int(latest['Volume']) if latest['Volume'] > 0 else 0,
                            "change_24h": round(latest['Close'] - prev['Close'], 2),
                            "change_percent": round((latest['Close'] - prev['Close']) / prev['Close'] * 100, 2),
                            "source": ticker_symbol
                        }
                except Exception as e:
                    print(f"⚠️ {ticker_symbol}: {e}")
                    continue
            
        except ImportError:
            print("⚠️ yfinance نصب نیست. نصب کن: pip install yfinance")
        except Exception as e:
            print(f"❌ خطا: {e}")
        
        return None
    
    
    def get_historical_data(self, days=30):
        """
        دریافت داده تاریخی قیمت طلا
        
        Args:
            days: تعداد روز (پیش‌فرض 30)
        
        Returns:
            list: لیست دیکشنری‌ها با اطلاعات روزانه
        """
        try:
            import yfinance as yf
            
            gold = yf.Ticker("GC=F")
            hist = gold.history(period=f"{days}d")
            
            data = []
            for date, row in hist.iterrows():
                data.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "open": round(row['Open'], 2),
                    "high": round(row['High'], 2),
                    "low": round(row['Low'], 2),
                    "close": round(row['Close'], 2),
                    "volume": int(row['Volume'])
                })
            
            return data
            
        except Exception as e:
            print(f"❌ خطا: {e}")
            return []
    
    
    def save_data(self, data, filename):
        """
        ذخیره داده در فایل JSON
        
        Args:
            data: داده برای ذخیره (dict یا list)
            filename: نام فایل (مثل: "price_2024.json")
        """
        filepath = os.path.join(self.data_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"✅ داده ذخیره شد: {filepath}")


# =============================================================================
# کلاس جمع‌آوری اخبار
# =============================================================================

class NewsCollector:
    """
    کلاس جمع‌آوری اخبار مرتبط با طلا
    
    منابع:
    1. RSS feeds (مثل Investing.com)
    2. اخبار نمونه (برای تست)
    
    روش استفاده:
        collector = NewsCollector()
        news = collector.get_gold_news()
        for item in news:
            print(item['title'])
    """
    
    def __init__(self):
        """سازنده - ایجاد پوشه اخبار"""
        self.data_dir = "./gold_data/news"
        os.makedirs(self.data_dir, exist_ok=True)
    
    
    def get_sample_news(self):
        """
        اخبار نمونه برای تست
        (وقتی RSS کار نکنه از این استفاده میشه)
        
        Returns:
            list: لیست اخبار نمونه
        """
        return [
            {
                "title": "Gold prices rise amid inflation concerns",
                "summary": "Gold prices increased by 1.2% as investors seek safe haven assets due to rising inflation data.",
                "source": "Reuters",
                "date": datetime.now().isoformat(),
                "url": "https://example.com/news1"
            },
            {
                "title": "Federal Reserve hints at rate pause",
                "summary": "The Fed signaled a potential pause in rate hikes, boosting gold prices as dollar weakens.",
                "source": "Bloomberg",
                "date": datetime.now().isoformat(),
                "url": "https://example.com/news2"
            },
            {
                "title": "Geopolitical tensions support gold demand",
                "summary": "Ongoing conflicts in Middle East drive investors toward gold as a safe haven.",
                "source": "CNBC",
                "date": datetime.now().isoformat(),
                "url": "https://example.com/news3"
            }
        ]
    
    
    def get_rss_news(self, rss_url):
        """
        دریافت اخبار از یک RSS feed
        
        Args:
            rss_url: آدرس RSS
            
        Returns:
            list: لیست اخبار
        """
        try:
            import feedparser
            
            # پارس کردن RSS
            feed = feedparser.parse(rss_url)
            news = []
            
            # فقط 10 تای اول
            for entry in feed.entries[:10]:
                news.append({
                    "title": entry.get('title', ''),
                    "summary": entry.get('summary', '')[:500],  # حداکثر 500 کاراکتر
                    "source": feed.feed.get('title', 'Unknown'),
                    "date": entry.get('published', datetime.now().isoformat()),
                    "url": entry.get('link', '')
                })
            
            return news
            
        except ImportError:
            print("⚠️ feedparser نصب نیست. نصب کن: pip install feedparser")
        except Exception as e:
            print(f"❌ خطا: {e}")
        
        return []
    
    
    def get_gold_news(self):
        """
        دریافت اخبار طلا از همه منابع
        
        این تابع اول RSS رو امتحان می‌کنه،
        اگه کار نکرد از اخبار نمونه استفاده می‌کنه.
        
        Returns:
            list: لیست اخبار
        """
        news = []
        
        # لیست RSS feeds مرتبط با طلا
        rss_feeds = [
            "https://www.investing.com/rss/news_301.rss",  # Investing.com Gold
            # می‌تونی RSS های دیگه اضافه کنی:
            # "https://www.kitco.com/rss/gold.xml",
        ]
        
        # دریافت از همه RSS ها
        for rss_url in rss_feeds:
            news.extend(self.get_rss_news(rss_url))
        
        # اگه هیچی نگرفتیم، از نمونه استفاده کن
        if not news:
            print("⚠️ RSS کار نکرد، از اخبار نمونه استفاده میشه")
            news = self.get_sample_news()
        
        return news


# =============================================================================
# تست ماژول
# =============================================================================

if __name__ == "__main__":
    """
    این بخش فقط وقتی اجرا میشه که مستقیم این فایل رو run کنی
    python data_collector.py
    """
    
    print("=" * 50)
    print("📊 تست جمع‌آوری داده")
    print("=" * 50)
    
    # تست قیمت طلا
    collector = GoldDataCollector()
    
    print("\n🔄 دریافت قیمت از API رایگان...")
    price = collector.get_gold_price_free()
    
    if price:
        print(f"💰 قیمت طلا: ${price['price']}")
        print(f"📅 زمان: {price['timestamp']}")
        print(f"🔗 منبع: {price['source']}")
    else:
        print("❌ خطا در دریافت قیمت")
    
    # تست اخبار
    print("\n" + "=" * 50)
    print("📰 دریافت اخبار...")
    
    news_collector = NewsCollector()
    news = news_collector.get_gold_news()
    
    print(f"✅ {len(news)} خبر دریافت شد:")
    for n in news[:3]:
        print(f"   • {n['title'][:50]}...")
