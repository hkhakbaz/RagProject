"""
=============================================================================
🔍 ماژول RAG برای آرشیو اخبار (News RAG)
=============================================================================

این ماژول اخبار رو آرشیو می‌کنه و امکان جستجوی هوشمند میده:
- ذخیره اخبار با embeddings
- جستجوی معنایی در آرشیو
- پاسخ به سوالات درباره اخبار گذشته

مثال سوالات:
- "خبرهای مثبت هفته پیش چی بود؟"
- "چه عواملی باعث افزایش طلا شده؟"
- "تحلیلگران درباره فدرال رزرو چی گفتن؟"

=============================================================================
"""

import os
import json
from datetime import datetime
from dotenv import load_dotenv

# LangChain imports
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()


# =============================================================================
# کلاس آرشیو اخبار با RAG
# =============================================================================

class NewsRAG:
    """
    سیستم RAG برای آرشیو و جستجوی اخبار
    
    روش استفاده:
        rag = NewsRAG()
        
        # اضافه کردن خبر
        rag.add_news(news_list)
        
        # جستجو
        results = rag.search("خبرهای مثبت")
        
        # پرسش و پاسخ
        answer = rag.ask("چه عواملی باعث افزایش طلا شده؟")
    """
    
    def __init__(self, db_path="./gold_data/news_archive"):
        """
        سازنده
        
        Args:
            db_path: مسیر ذخیره دیتابیس
        """
        self.db_path = db_path
        os.makedirs(db_path, exist_ok=True)
        
        # گرفتن API key
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("⚠️ OPENAI_API_KEY تنظیم نشده!")
        
        # ساخت embeddings و LLM
        print("🔄 در حال اتصال به OpenAI...")
        self.embeddings = OpenAIEmbeddings(openai_api_key=api_key)
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0.3,
            openai_api_key=api_key
        )
        
        # بارگذاری دیتابیس موجود یا ساخت جدید
        self.vectorstore = None
        self.load_or_create_db()
        
        # تنظیم QA chain
        self.qa_chain = None
        if self.vectorstore:
            self._setup_qa_chain()
        
        print("✅ سیستم RAG آماده است")
    
    
    def load_or_create_db(self):
        """بارگذاری دیتابیس موجود یا ایجاد خالی"""
        index_file = os.path.join(self.db_path, "index.faiss")
        
        if os.path.exists(index_file):
            try:
                self.vectorstore = FAISS.load_local(
                    self.db_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                # شمارش اسناد
                doc_count = len(self.vectorstore.docstore._dict)
                print(f"✅ آرشیو بارگذاری شد ({doc_count} خبر)")
            except Exception as e:
                print(f"⚠️ خطا در بارگذاری: {e}")
                self.vectorstore = None
        else:
            print("📭 آرشیو خالی است - اولین خبر رو اضافه کن!")
    
    
    def _setup_qa_chain(self):
        """تنظیم زنجیره پرسش و پاسخ"""
        
        # پرامپت فارسی برای تحلیل
        template = """تو یک تحلیلگر بازار طلا هستی که به آرشیو اخبار دسترسی داری.

بر اساس اخبار زیر، به سوال کاربر پاسخ بده:

📰 اخبار مرتبط:
{context}

❓ سوال: {question}

📝 دستورالعمل:
1. فقط بر اساس اخبار بالا جواب بده
2. اگه اطلاعات کافی نیست، بگو
3. تاریخ و منبع رو ذکر کن
4. خلاصه و مفید باش

پاسخ:"""
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        # تنظیم retriever
        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": 5}  # 5 خبر مرتبط
        )
        
        # ساخت chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True
        )
    
    
    def add_news(self, news_list):
        """
        اضافه کردن اخبار به آرشیو
        
        Args:
            news_list: لیست اخبار (هر کدوم dict با title, summary, source, date)
        
        Returns:
            int: تعداد اخبار اضافه شده
        """
        if not news_list:
            return 0
        
        # تبدیل به Document های LangChain
        documents = []
        
        for news in news_list:
            # ساخت متن کامل
            content = f"""
عنوان: {news.get('title', '')}

متن: {news.get('summary', '')}

منبع: {news.get('source', 'نامشخص')}
تاریخ: {news.get('date', datetime.now().isoformat())[:10]}
"""
            
            # ساخت Document
            doc = Document(
                page_content=content,
                metadata={
                    "title": news.get('title', ''),
                    "source": news.get('source', ''),
                    "date": news.get('date', datetime.now().isoformat()),
                    "sentiment": news.get('sentiment', 'unknown')
                }
            )
            documents.append(doc)
        
        # اضافه به vectorstore
        if self.vectorstore is None:
            # اولین بار - ساخت جدید
            self.vectorstore = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
        else:
            # اضافه به موجود
            new_db = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
            self.vectorstore.merge_from(new_db)
        
        # ذخیره
        self.vectorstore.save_local(self.db_path)
        
        # آپدیت QA chain
        self._setup_qa_chain()
        
        print(f"✅ {len(documents)} خبر به آرشیو اضافه شد")
        return len(documents)
    
    
    def search(self, query, num_results=5):
        """
        جستجوی معنایی در آرشیو
        
        Args:
            query: متن جستجو
            num_results: تعداد نتایج
            
        Returns:
            list: لیست اخبار مرتبط
        """
        if not self.vectorstore:
            return []
        
        # جستجوی معنایی
        results = self.vectorstore.similarity_search(query, k=num_results)
        
        # تبدیل به فرمت ساده‌تر
        news_list = []
        for doc in results:
            news_list.append({
                "content": doc.page_content,
                "title": doc.metadata.get('title', ''),
                "source": doc.metadata.get('source', ''),
                "date": doc.metadata.get('date', ''),
                "sentiment": doc.metadata.get('sentiment', '')
            })
        
        return news_list
    
    
    def ask(self, question):
        """
        پرسیدن سوال از آرشیو اخبار
        
        Args:
            question: سوال کاربر
            
        Returns:
            dict: {
                "answer": پاسخ,
                "sources": منابع استفاده شده
            }
        """
        if not self.qa_chain:
            return {
                "answer": "⚠️ آرشیو خالی است. اول اخبار اضافه کن!",
                "sources": []
            }
        
        try:
            # پرسش از chain
            result = self.qa_chain({"query": question})
            
            # استخراج منابع
            sources = []
            for doc in result.get('source_documents', []):
                sources.append({
                    "title": doc.metadata.get('title', ''),
                    "date": doc.metadata.get('date', '')[:10],
                    "source": doc.metadata.get('source', '')
                })
            
            return {
                "answer": result['result'],
                "sources": sources
            }
            
        except Exception as e:
            return {
                "answer": f"❌ خطا: {e}",
                "sources": []
            }
    
    
    def get_stats(self):
        """
        آمار آرشیو
        
        Returns:
            dict: آمار
        """
        if not self.vectorstore:
            return {
                "total_news": 0,
                "status": "خالی"
            }
        
        doc_count = len(self.vectorstore.docstore._dict)
        
        return {
            "total_news": doc_count,
            "status": "فعال",
            "db_path": self.db_path
        }
    
    
    def clear_archive(self):
        """پاک کردن کل آرشیو"""
        import shutil
        
        if os.path.exists(self.db_path):
            shutil.rmtree(self.db_path)
            os.makedirs(self.db_path, exist_ok=True)
        
        self.vectorstore = None
        self.qa_chain = None
        
        print("🗑️ آرشیو پاک شد")


# =============================================================================
# تست
# =============================================================================

if __name__ == "__main__":
    print("=" * 50)
    print("🔍 تست سیستم RAG اخبار")
    print("=" * 50)
    
    # ساخت RAG
    rag = NewsRAG()
    
    # آمار
    stats = rag.get_stats()
    print(f"\n📊 آمار آرشیو: {stats['total_news']} خبر")
    
    # تست اضافه کردن خبر
    test_news = [
        {
            "title": "Gold surges on Fed rate cut expectations",
            "summary": "Gold prices jumped 2% today as markets anticipate Federal Reserve rate cuts in 2024.",
            "source": "Reuters",
            "date": "2024-12-10"
        },
        {
            "title": "Dollar weakness supports gold",
            "summary": "The US dollar fell to a 3-month low, providing support for gold prices.",
            "source": "Bloomberg",
            "date": "2024-12-09"
        }
    ]
    
    print("\n➕ اضافه کردن اخبار تست...")
    rag.add_news(test_news)
    
    # تست جستجو
    print("\n🔍 جستجو: 'فدرال رزرو'")
    results = rag.search("فدرال رزرو")
    for r in results[:2]:
        print(f"   • {r['title'][:50]}...")
    
    # تست پرسش
    print("\n❓ سوال: 'چرا قیمت طلا افزایش یافت؟'")
    answer = rag.ask("چرا قیمت طلا افزایش یافت؟")
    print(f"\n💬 پاسخ:\n{answer['answer']}")

