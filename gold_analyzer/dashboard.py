"""
داشبورد تحلیل طلا با Gradio
"""

import sys
import os
import json

# اضافه کردن مسیر پروژه
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import gradio as gr
from datetime import datetime
from data_collector import GoldDataCollector, NewsCollector
from sentiment import SentimentAnalyzer
from news_rag import NewsRAG


# متغیرهای گلوبال
gold_collector = None
news_collector = None
sentiment_analyzer = None
news_rag = None  # سیستم RAG برای آرشیو
user_news = []  # اخبار اضافه شده توسط کاربر
analysis_history = []  # تاریخچه تحلیل‌ها


def initialize():
    """راه‌اندازی اولیه"""
    global gold_collector, news_collector, sentiment_analyzer, news_rag
    
    gold_collector = GoldDataCollector()
    news_collector = NewsCollector()
    
    # بارگذاری اخبار کاربر از فایل
    load_user_news()
    
    try:
        sentiment_analyzer = SentimentAnalyzer()
        
        # راه‌اندازی RAG
        try:
            news_rag = NewsRAG()
            stats = news_rag.get_stats()
            rag_status = f"📚 آرشیو: {stats['total_news']} خبر"
        except Exception as e:
            news_rag = None
            rag_status = f"⚠️ RAG: {e}"
        
        return f"✅ سیستم آماده است | {rag_status}"
    except Exception as e:
        return f"⚠️ خطا در راه‌اندازی: {e}"


# =============================================================================
# توابع RAG
# =============================================================================

def archive_current_news():
    """آرشیو کردن اخبار فعلی در RAG"""
    global news_rag, user_news, news_collector, sentiment_analyzer
    
    if not news_rag:
        return "⚠️ سیستم RAG راه‌اندازی نشده"
    
    # جمع‌آوری همه اخبار
    all_news = []
    
    # اخبار کاربر
    all_news.extend(user_news)
    
    # اخبار خودکار
    if news_collector:
        auto_news = news_collector.get_gold_news()
        all_news.extend(auto_news)
    
    if not all_news:
        return "⚠️ هیچ خبری برای آرشیو وجود ندارد"
    
    # تحلیل احساسات قبل از آرشیو
    if sentiment_analyzer:
        for news in all_news:
            if 'sentiment' not in news:
                try:
                    text = f"{news.get('title', '')} {news.get('summary', '')}"
                    analysis = sentiment_analyzer.analyze_single(text)
                    news['sentiment'] = analysis.get('sentiment', 'unknown')
                except:
                    news['sentiment'] = 'unknown'
    
    # آرشیو
    count = news_rag.add_news(all_news)
    
    stats = news_rag.get_stats()
    return f"✅ {count} خبر آرشیو شد | کل آرشیو: {stats['total_news']} خبر"


def search_archive(query):
    """جستجو در آرشیو"""
    global news_rag
    
    if not news_rag:
        return "⚠️ سیستم RAG راه‌اندازی نشده"
    
    if not query.strip():
        return "⚠️ یک عبارت برای جستجو وارد کنید"
    
    results = news_rag.search(query, num_results=5)
    
    if not results:
        return "📭 نتیجه‌ای یافت نشد"
    
    output = f"### 🔍 نتایج جستجو برای: {query}\n\n"
    
    for i, news in enumerate(results, 1):
        output += f"**{i}. {news['title'][:60]}...**\n"
        output += f"📅 {news['date'][:10]} | 📌 {news['source']}\n"
        output += f"```\n{news['content'][:300]}...\n```\n\n"
    
    return output


def ask_archive(question):
    """پرسش از آرشیو با AI"""
    global news_rag
    
    if not news_rag:
        return "⚠️ سیستم RAG راه‌اندازی نشده", ""
    
    if not question.strip():
        return "⚠️ یک سوال وارد کنید", ""
    
    result = news_rag.ask(question)
    
    # فرمت منابع
    sources_text = ""
    if result['sources']:
        sources_text = "**📚 منابع:**\n"
        for src in result['sources']:
            sources_text += f"• {src['title'][:40]}... ({src['date']})\n"
    
    return result['answer'], sources_text


def get_archive_stats():
    """آمار آرشیو"""
    global news_rag
    
    if not news_rag:
        return "⚠️ RAG راه‌اندازی نشده"
    
    try:
        stats = news_rag.get_stats()
        
        return f"""
### 📊 آمار آرشیو

| شاخص | مقدار |
|------|-------|
| **تعداد اخبار** | {stats.get('total_news', 0)} |
| **وضعیت** | {stats.get('status', 'نامشخص')} |
"""
    except Exception as e:
        return f"⚠️ خطا در دریافت آمار: {e}"


def load_user_news():
    """بارگذاری اخبار کاربر از فایل"""
    global user_news
    
    news_file = "./gold_data/user_news.json"
    if os.path.exists(news_file):
        try:
            with open(news_file, 'r', encoding='utf-8') as f:
                user_news = json.load(f)
            print(f"✅ {len(user_news)} خبر کاربر بارگذاری شد")
        except:
            user_news = []


def save_user_news():
    """ذخیره اخبار کاربر"""
    global user_news
    
    os.makedirs("./gold_data", exist_ok=True)
    news_file = "./gold_data/user_news.json"
    
    with open(news_file, 'w', encoding='utf-8') as f:
        json.dump(user_news, f, ensure_ascii=False, indent=2)


def add_news(title, content, source):
    """اضافه کردن خبر جدید"""
    global user_news
    
    if not title.strip() or not content.strip():
        return "⚠️ عنوان و متن خبر الزامی است", get_user_news_list()
    
    news_item = {
        "title": title.strip(),
        "summary": content.strip()[:1000],
        "source": source.strip() if source.strip() else "کاربر",
        "date": datetime.now().isoformat(),
        "user_added": True
    }
    
    user_news.append(news_item)
    save_user_news()
    
    return f"✅ خبر «{title[:30]}...» اضافه شد", get_user_news_list()


def delete_news(index):
    """حذف خبر"""
    global user_news
    
    try:
        idx = int(index) - 1
        if 0 <= idx < len(user_news):
            deleted = user_news.pop(idx)
            save_user_news()
            return f"✅ خبر «{deleted['title'][:30]}...» حذف شد", get_user_news_list()
    except:
        pass
    
    return "⚠️ خبر پیدا نشد", get_user_news_list()


def get_user_news_list():
    """لیست اخبار کاربر"""
    global user_news
    
    if not user_news:
        return "📭 هنوز خبری اضافه نشده"
    
    output = f"### 📰 اخبار شما ({len(user_news)} خبر)\n\n"
    
    for i, news in enumerate(user_news, 1):
        date = news.get('date', '')[:10]
        output += f"**{i}. {news['title'][:50]}...**\n"
        output += f"   📅 {date} | 📌 {news['source']}\n\n"
    
    return output


def clear_all_news():
    """پاک کردن همه اخبار"""
    global user_news
    user_news = []
    save_user_news()
    return "✅ همه اخبار پاک شد", get_user_news_list()


def get_current_status():
    """دریافت وضعیت فعلی بازار"""
    global gold_collector, news_collector, sentiment_analyzer
    
    if not gold_collector:
        initialize()
    
    # قیمت طلا - اول از API رایگان
    price = gold_collector.get_gold_price_free()
    if not price:
        price = gold_collector.get_gold_price_yfinance()
    
    price_text = f"""
## 💰 قیمت طلا

| شاخص | مقدار |
|------|-------|
| **قیمت فعلی** | ${price['price']:,.2f} |
| **تغییر روزانه** | {price.get('change_percent', 0):+.2f}% |
| **بالاترین** | ${price.get('high', price['price']):,.2f} |
| **پایین‌ترین** | ${price.get('low', price['price']):,.2f} |

⏰ آخرین بروزرسانی: {datetime.now().strftime('%Y-%m-%d %H:%M')}
"""
    
    return price_text, price


def get_news_analysis():
    """دریافت و تحلیل اخبار"""
    global news_collector, sentiment_analyzer, user_news
    
    if not news_collector:
        initialize()
    
    # دریافت اخبار اتوماتیک + اخبار کاربر
    auto_news = news_collector.get_gold_news()
    all_news = user_news + auto_news  # اول اخبار کاربر
    
    if not all_news:
        return "⚠️ هیچ خبری وجود ندارد", ""
    
    if not sentiment_analyzer:
        return "⚠️ تحلیلگر راه‌اندازی نشده", ""
    
    # تحلیل احساسات
    analysis = sentiment_analyzer.analyze_batch(all_news)
    
    # ساخت متن خروجی
    sentiment_text = f"""
## 📊 تحلیل احساسات اخبار

| شاخص | مقدار |
|------|-------|
| **تعداد اخبار** | {analysis['news_count']} |
| **امتیاز کلی** | {analysis['average_score']:.2f} از ۱ |
| **وضعیت** | {analysis['overall_sentiment']} |

---

### 📰 جزئیات اخبار:
"""
    
    for i, detail in enumerate(analysis['details'][:5], 1):
        emoji = "🟢" if detail['sentiment'] == 'positive' else "🔴" if detail['sentiment'] == 'negative' else "🟡"
        sentiment_text += f"""
**{i}. {detail['title'][:60]}...**
- {emoji} احساسات: {detail['sentiment']} (امتیاز: {detail['score']:.2f})
- 📝 {detail['summary']}
- 💡 {detail['impact']}
"""
    
    sources = ", ".join(set(d.get('source', '') for d in analysis['details']))
    
    return sentiment_text, sources


def get_full_analysis():
    """تحلیل کامل"""
    global gold_collector, news_collector, sentiment_analyzer
    
    if not gold_collector:
        initialize()
    
    # قیمت - اول از API رایگان
    price = gold_collector.get_gold_price_free()
    if not price:
        price = gold_collector.get_gold_price_yfinance()
    
    # اخبار
    news = news_collector.get_gold_news()
    
    if not sentiment_analyzer:
        return "⚠️ تحلیلگر راه‌اندازی نشده"
    
    # خلاصه بازار
    try:
        result = sentiment_analyzer.get_market_summary(news, price)
        
        output = f"""
# 📈 گزارش تحلیل بازار طلا

## 💰 قیمت فعلی: ${price['price']:,.2f} ({price.get('change_percent', 0):+.2f}%)

---

## 🧠 تحلیل هوش مصنوعی:

{result['market_summary']}

---

## 📊 آمار احساسات:
- امتیاز کلی: **{result['sentiment_analysis']['average_score']:.2f}** از ۱
- وضعیت: **{result['sentiment_analysis']['overall_sentiment']}**
- تعداد اخبار بررسی شده: **{result['sentiment_analysis']['news_count']}**

---

⏰ زمان گزارش: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        return output
        
    except Exception as e:
        return f"❌ خطا در تحلیل: {e}"


# ساخت رابط کاربری
with gr.Blocks(title="📊 تحلیل بازار طلا") as demo:
    
    gr.Markdown("""
    # 📊 سیستم تحلیل بازار طلا
    
    تحلیل قیمت، اخبار و احساسات بازار طلا با هوش مصنوعی
    """)
    
    with gr.Tabs():
        # تب اصلی - داشبورد
        with gr.Tab("📊 داشبورد"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 💰 قیمت طلا")
                    price_output = gr.Markdown()
                    refresh_price_btn = gr.Button("🔄 بروزرسانی قیمت", variant="secondary")
                
                with gr.Column(scale=2):
                    gr.Markdown("### 📰 تحلیل اخبار")
                    sentiment_output = gr.Markdown()
                    sources_output = gr.Markdown()
                    refresh_news_btn = gr.Button("🔄 بروزرسانی اخبار", variant="secondary")
            
            gr.Markdown("---")
            
            with gr.Row():
                full_analysis_btn = gr.Button("🧠 تحلیل کامل با AI", variant="primary", size="lg")
            
            full_analysis_output = gr.Markdown()
        
        # تب اخبار - ورود اخبار کاربر
        with gr.Tab("📰 اخبار من"):
            gr.Markdown("""
            ### ➕ اضافه کردن خبر یا مقاله
            
            اخبار و مقالات تحلیلی خود را اینجا وارد کنید تا در تحلیل استفاده شود.
            """)
            
            with gr.Row():
                with gr.Column(scale=2):
                    news_title = gr.Textbox(
                        label="📌 عنوان خبر",
                        placeholder="مثال: افزایش قیمت طلا به دلیل تنش‌های خاورمیانه"
                    )
                    news_content = gr.Textbox(
                        label="📝 متن خبر یا مقاله",
                        placeholder="متن کامل خبر یا خلاصه آن را وارد کنید...",
                        lines=5
                    )
                    news_source = gr.Textbox(
                        label="🔗 منبع (اختیاری)",
                        placeholder="مثال: Reuters, Bloomberg, تحلیل شخصی"
                    )
                    
                    with gr.Row():
                        add_news_btn = gr.Button("➕ افزودن خبر", variant="primary")
                        clear_news_btn = gr.Button("🗑️ پاک کردن همه", variant="secondary")
                    
                    add_news_status = gr.Markdown()
                
                with gr.Column(scale=1):
                    gr.Markdown("### 📋 اخبار ذخیره شده")
                    user_news_list = gr.Markdown(value=get_user_news_list())
                    
                    with gr.Row():
                        delete_index = gr.Number(label="شماره خبر برای حذف", precision=0)
                        delete_btn = gr.Button("🗑️ حذف", variant="secondary")
        
        # تب RAG - جستجو در آرشیو
        with gr.Tab("🔍 آرشیو اخبار (RAG)"):
            gr.Markdown("""
            ### 🔍 جستجوی هوشمند در آرشیو اخبار
            
            اخبار رو آرشیو کن و بعداً سوال بپرس!
            """)
            
            with gr.Row():
                with gr.Column(scale=2):
                    # بخش پرسش و پاسخ
                    gr.Markdown("#### ❓ از آرشیو سوال بپرس")
                    rag_question = gr.Textbox(
                        label="سوال شما",
                        placeholder="مثال: چه عواملی باعث افزایش طلا شده؟",
                        lines=2
                    )
                    ask_rag_btn = gr.Button("🤖 پرسش از AI", variant="primary")
                    rag_answer = gr.Markdown(label="پاسخ")
                    rag_sources = gr.Markdown(label="منابع")
                    
                    gr.Markdown("---")
                    
                    # بخش جستجو
                    gr.Markdown("#### 🔎 جستجوی ساده")
                    search_query = gr.Textbox(
                        label="عبارت جستجو",
                        placeholder="مثال: فدرال رزرو، تورم، ..."
                    )
                    search_btn = gr.Button("🔍 جستجو")
                    search_results = gr.Markdown()
                
                with gr.Column(scale=1):
                    gr.Markdown("#### 📊 مدیریت آرشیو")
                    archive_stats = gr.Markdown(value="⏳ در حال بارگذاری...")
                    
                    archive_btn = gr.Button("📥 آرشیو اخبار فعلی", variant="secondary")
                    archive_status = gr.Markdown()
                    
                    refresh_stats_btn = gr.Button("🔄 بروزرسانی آمار")
        
        # تب تاریخچه
        with gr.Tab("📈 تاریخچه"):
            gr.Markdown("""
            ### 📈 تاریخچه تحلیل‌ها
            
            ⏳ به زودی: نمودار روند قیمت و تاریخچه تحلیل‌ها
            """)
            history_output = gr.Markdown("🔜 این بخش در حال توسعه است...")
    
    status_output = gr.Markdown()
    
    # رویدادها - داشبورد
    refresh_price_btn.click(
        fn=lambda: get_current_status()[0],
        outputs=[price_output]
    )
    
    refresh_news_btn.click(
        fn=lambda: get_news_analysis()[0],
        outputs=[sentiment_output]
    )
    
    full_analysis_btn.click(
        fn=get_full_analysis,
        outputs=[full_analysis_output]
    )
    
    # رویدادها - اخبار کاربر
    add_news_btn.click(
        fn=add_news,
        inputs=[news_title, news_content, news_source],
        outputs=[add_news_status, user_news_list]
    )
    
    delete_btn.click(
        fn=delete_news,
        inputs=[delete_index],
        outputs=[add_news_status, user_news_list]
    )
    
    clear_news_btn.click(
        fn=clear_all_news,
        outputs=[add_news_status, user_news_list]
    )
    
    # رویدادها - RAG
    ask_rag_btn.click(
        fn=ask_archive,
        inputs=[rag_question],
        outputs=[rag_answer, rag_sources]
    )
    
    rag_question.submit(
        fn=ask_archive,
        inputs=[rag_question],
        outputs=[rag_answer, rag_sources]
    )
    
    search_btn.click(
        fn=search_archive,
        inputs=[search_query],
        outputs=[search_results]
    )
    
    search_query.submit(
        fn=search_archive,
        inputs=[search_query],
        outputs=[search_results]
    )
    
    archive_btn.click(
        fn=archive_current_news,
        outputs=[archive_status]
    )
    
    refresh_stats_btn.click(
        fn=get_archive_stats,
        outputs=[archive_stats]
    )
    
    # هنگام لود شدن
    def on_load():
        status = initialize()
        stats = get_archive_stats()
        return status, stats
    
    demo.load(
        fn=on_load,
        outputs=[status_output, archive_stats]
    )


if __name__ == "__main__":
    print("🚀 در حال راه‌اندازی داشبورد...")
    print("📍 آدرس: http://localhost:7880")
    demo.launch(
        server_name="0.0.0.0",
        server_port=7880,
        share=False,
        inbrowser=True
    )

