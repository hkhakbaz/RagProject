"""
=============================================================================
🧠 ماژول تحلیل احساسات (Sentiment Analyzer)
=============================================================================

این ماژول با استفاده از GPT احساسات اخبار را تحلیل می‌کند:
- مثبت (positive): خبر خوب برای طلا
- منفی (negative): خبر بد برای طلا  
- خنثی (neutral): بدون تأثیر خاص

نکته: این ماژول از OpenAI API استفاده می‌کنه و هزینه داره!

نویسنده: [Your Name]
تاریخ: 2024
=============================================================================
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

# بارگذاری API key از فایل .env
load_dotenv()


# =============================================================================
# کلاس تحلیلگر احساسات
# =============================================================================

class SentimentAnalyzer:
    """
    تحلیل احساسات اخبار با GPT
    
    روش استفاده:
        analyzer = SentimentAnalyzer()
        result = analyzer.analyze_single("Gold prices surge 5%")
        print(result['sentiment'])  # "positive"
        print(result['score'])      # 0.85
    """
    
    def __init__(self):
        """
        سازنده کلاس
        
        Raises:
            ValueError: اگه OPENAI_API_KEY تنظیم نشده باشه
        """
        # گرفتن API key از محیط
        api_key = os.getenv("OPENAI_API_KEY")
        
        if not api_key:
            raise ValueError("⚠️ OPENAI_API_KEY تنظیم نشده! در فایل .env قرار بده.")
        
        # ساخت client برای اتصال به OpenAI
        self.client = OpenAI(api_key=api_key)
    
    
    def analyze_single(self, text):
        """
        تحلیل احساسات یک متن (خبر یا مقاله)
        
        Args:
            text: متن خبر برای تحلیل
            
        Returns:
            dict: نتیجه تحلیل شامل:
                {
                    "sentiment": "positive" | "negative" | "neutral",
                    "score": 0.0 تا 1.0 (1 = خیلی مثبت برای طلا),
                    "confidence": اطمینان از تحلیل,
                    "summary": "خلاصه فارسی خبر",
                    "impact": "تأثیر احتمالی بر قیمت طلا"
                }
        """
        try:
            # ارسال درخواست به GPT
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",  # مدل ارزان‌تر و سریع‌تر
                messages=[
                    {
                        # System prompt: به GPT میگه چیکار کنه
                        "role": "system",
                        "content": """تو یک تحلیلگر بازار طلا هستی.
                        وظیفه: تحلیل احساسات خبر و تأثیر آن بر قیمت طلا.
                        
                        پاسخ را دقیقاً در این فرمت JSON بده:
                        {
                            "sentiment": "positive" یا "negative" یا "neutral",
                            "score": عدد بین 0 تا 1 (1 = خیلی مثبت برای طلا),
                            "confidence": عدد بین 0 تا 1,
                            "summary": "خلاصه یک خطی به فارسی",
                            "impact": "تأثیر بر طلا به فارسی (مثلاً: افزایش قیمت محتمل)"
                        }"""
                    },
                    {
                        # User prompt: خبر برای تحلیل
                        "role": "user",
                        "content": f"این خبر را تحلیل کن:\n\n{text}"
                    }
                ],
                temperature=0.3,  # پایین = پاسخ قابل پیش‌بینی‌تر
                max_tokens=300    # حداکثر طول پاسخ
            )
            
            # خواندن پاسخ GPT
            result_text = response.choices[0].message.content
            
            # تبدیل متن JSON به دیکشنری
            import json
            
            # حذف ``` اگه GPT اضافه کرده
            result_text = result_text.strip()
            if result_text.startswith("```"):
                result_text = result_text.split("```")[1]
                if result_text.startswith("json"):
                    result_text = result_text[4:]
            
            result = json.loads(result_text)
            return result
            
        except Exception as e:
            print(f"❌ خطا در تحلیل: {e}")
            
            # پاسخ پیش‌فرض در صورت خطا
            return {
                "sentiment": "neutral",
                "score": 0.5,
                "confidence": 0.0,
                "summary": "خطا در تحلیل",
                "impact": "نامشخص"
            }
    
    
    def analyze_batch(self, news_list):
        """
        تحلیل چند خبر و محاسبه میانگین
        
        Args:
            news_list: لیست اخبار (هر کدوم باید title و summary داشته باشه)
            
        Returns:
            dict: نتیجه کلی شامل:
                {
                    "news_count": تعداد اخبار,
                    "average_score": میانگین امتیاز (0-1),
                    "overall_sentiment": "مثبت 📈" | "منفی 📉" | "خنثی ➡️",
                    "details": لیست تحلیل هر خبر
                }
        """
        results = []
        total_score = 0
        
        # تحلیل هر خبر
        for news in news_list:
            # ترکیب عنوان و خلاصه
            text = f"{news.get('title', '')}\n{news.get('summary', '')}"
            
            # تحلیل
            analysis = self.analyze_single(text)
            
            # ذخیره نتیجه
            results.append({
                "title": news.get('title', ''),
                "source": news.get('source', ''),
                **analysis  # اضافه کردن همه فیلدهای تحلیل
            })
            
            total_score += analysis['score']
        
        # محاسبه میانگین
        avg_score = total_score / len(results) if results else 0.5
        
        # تعیین احساسات کلی بر اساس میانگین
        if avg_score > 0.6:
            overall = "مثبت 📈"
        elif avg_score < 0.4:
            overall = "منفی 📉"
        else:
            overall = "خنثی ➡️"
        
        return {
            "news_count": len(results),
            "average_score": round(avg_score, 2),
            "overall_sentiment": overall,
            "details": results
        }
    
    
    def get_market_summary(self, news_list, gold_price):
        """
        تولید خلاصه کلی بازار با AI
        
        این تابع یه گزارش کامل با استفاده از:
        1. قیمت فعلی طلا
        2. تحلیل احساسات اخبار
        3. GPT برای نوشتن خلاصه
        
        Args:
            news_list: لیست اخبار
            gold_price: دیکشنری قیمت طلا
            
        Returns:
            dict: گزارش کامل
        """
        # اول تحلیل احساسات
        analysis = self.analyze_batch(news_list)
        
        # ساختن prompt برای GPT
        prompt = f"""
        بر اساس اطلاعات زیر، یک خلاصه کوتاه (۳-۴ جمله) از وضعیت بازار طلا بنویس:
        
        قیمت فعلی طلا: ${gold_price['price']}
        تغییر روزانه: {gold_price.get('change_percent', 0)}%
        
        تحلیل احساسات اخبار:
        - تعداد اخبار: {analysis['news_count']}
        - امتیاز کلی: {analysis['average_score']} از ۱
        - وضعیت: {analysis['overall_sentiment']}
        
        خلاصه اخبار:
        """
        
        # اضافه کردن خلاصه هر خبر
        for detail in analysis['details'][:5]:
            prompt += f"\n- {detail['summary']}"
        
        try:
            # درخواست به GPT برای نوشتن خلاصه
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {
                        "role": "system", 
                        "content": "تو یک تحلیلگر بازار طلا هستی. خلاصه‌ای مفید و کاربردی بنویس."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,
                max_tokens=300
            )
            
            summary = response.choices[0].message.content
            
        except Exception as e:
            summary = f"خطا در تولید خلاصه: {e}"
        
        return {
            "gold_price": gold_price,
            "sentiment_analysis": analysis,
            "market_summary": summary
        }


# =============================================================================
# تست ماژول
# =============================================================================

if __name__ == "__main__":
    """تست تحلیل احساسات"""
    
    print("=" * 50)
    print("🧠 تست تحلیل احساسات")
    print("=" * 50)
    
    # ساخت تحلیلگر
    try:
        analyzer = SentimentAnalyzer()
    except ValueError as e:
        print(f"❌ {e}")
        exit(1)
    
    # یه خبر تست
    test_news = """
    Gold prices surged 2% today as Federal Reserve signals potential rate cuts, 
    weakening the dollar and boosting demand for safe-haven assets.
    """
    
    print(f"\n📰 خبر تست:\n{test_news[:100]}...")
    print("\n🔍 در حال تحلیل...")
    
    # تحلیل
    result = analyzer.analyze_single(test_news)
    
    # نمایش نتیجه
    print(f"\n📊 نتیجه تحلیل:")
    print(f"   احساسات: {result['sentiment']}")
    print(f"   امتیاز: {result['score']}")
    print(f"   اطمینان: {result['confidence']}")
    print(f"   خلاصه: {result['summary']}")
    print(f"   تأثیر: {result['impact']}")
