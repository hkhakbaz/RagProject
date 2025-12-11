"""
مثال ساده RAG (Retrieval-Augmented Generation) با Python
این مثال از LangChain و FAISS استفاده می‌کند
"""

import sys
import io
import os

# تنظیم encoding برای Windows console (برای نمایش بهتر فارسی)
if sys.platform == 'win32':
    try:
        # تغییر code page به UTF-8
        os.system('chcp 65001 >nul 2>&1')

        # تنظیم console code page
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleOutputCP(65001)  # UTF-8
        kernel32.SetConsoleCP(65001)        # UTF-8
    except Exception:
        pass

    # بازنویسی stdout و stderr با UTF-8 (در صورت امکان)
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer,
            encoding="utf-8",
            errors="replace",
            line_buffering=True,
        )
    if hasattr(sys.stderr, "buffer"):
        sys.stderr = io.TextIOWrapper(
            sys.stderr.buffer,
            encoding="utf-8",
            errors="replace",
            line_buffering=True,
        )

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from dotenv import load_dotenv


class SimpleRAG:
    def __init__(self, openai_api_key=None):
        """
        مقداردهی اولیه RAG با استفاده از OpenAI (نیازمند API key)

        Args:
            openai_api_key: کلید API OpenAI (در صورت عدم ارسال، از متغیر محیطی OPENAI_API_KEY
                            یا فایل .env استفاده می‌شود)
        """
        # بارگذاری متغیرهای محیطی از .env (اگر وجود داشته باشد)
        load_dotenv()

        # تنظیم API key در متغیر محیطی (در صورت ارسال مستقیم)
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "⚠️  OPENAI_API_KEY تنظیم نشده است.\n"
                "لطفاً یکی از روش‌های زیر را انجام دهید:\n"
                "1. در فایل .env بنویسید:\n"
                "   OPENAI_API_KEY=sk-...\n"
                "2. یا در سیستم به صورت متغیر محیطی تنظیم کنید.\n"
                "3. یا در کد از این الگو استفاده کنید:\n"
                "   rag = SimpleRAG(openai_api_key='sk-...')"
            )

        # ایجاد embeddings و LLM با OpenAI
        try:
            print("🔄 در حال اتصال به OpenAI...")
            self.embeddings = OpenAIEmbeddings(openai_api_key=api_key)
            self.llm = ChatOpenAI(
                temperature=0.3,  # کمی افزایش برای پاسخ‌های تحلیلی‌تر (اما هنوز دقیق)
                model="gpt-3.5-turbo",
                openai_api_key=api_key,
            )
            print("✅ اتصال به OpenAI برقرار شد")
        except Exception as e:
            error_msg = str(e)
            if "insufficient_quota" in error_msg or "429" in error_msg:
                raise ValueError(
                    "⚠️  سقف مصرف (quota) API key شما تمام شده است!\n\n"
                    "راه‌حل:\n"
                    "1. به https://platform.openai.com/account/billing بروید\n"
                    "2. credit یا subscription اضافه کنید\n"
                    "3. یا از یک API key جدید با quota استفاده کنید\n\n"
                    "برای دریافت API key جدید:\n"
                    "https://platform.openai.com/api-keys"
                )
            elif "unsupported_country" in error_msg or "403" in error_msg:
                raise ValueError(
                    "⚠️  منطقه جغرافیایی شما پشتیبانی نمی‌شود!\n\n"
                    "راه‌حل:\n"
                    "1. از VPN استفاده کنید\n"
                    "2. یا از یک API key که محدودیت جغرافیایی ندارد استفاده کنید"
                )
            else:
                raise RuntimeError(f"خطا در اتصال به OpenAI: {e}")

        # Vector store و زنجیره QA
        self.vectorstore = None
        self.qa_chain = None
    
    def load_documents(self, file_paths):
        """
        بارگذاری اسناد از فایل‌های متنی
        
        Args:
            file_paths: لیست مسیر فایل‌ها (می‌تواند یک فایل یا لیست فایل‌ها باشد)
        
        Returns:
            لیست اسناد بارگذاری شده
        """
        # تبدیل به لیست در صورت نیاز
        if isinstance(file_paths, str):
            file_paths = [file_paths]
        
        documents = []
        total_size = 0
        
        for file_path in file_paths:
            try:
                # بررسی وجود فایل
                if not os.path.exists(file_path):
                    print(f"⚠️  فایل پیدا نشد: {file_path}")
                    continue
                
                # محاسبه حجم فایل
                file_size = os.path.getsize(file_path)
                total_size += file_size
                file_size_mb = file_size / (1024 * 1024)
                
                # بارگذاری فایل
                loader = TextLoader(file_path, encoding='utf-8')
                docs = loader.load()
                documents.extend(docs)
                
                # نمایش اطلاعات
                chars = sum(len(doc.page_content) for doc in docs)
                print(f"✓ فایل {file_path} بارگذاری شد")
                print(f"  - حجم: {file_size_mb:.2f} MB")
                print(f"  - تعداد کاراکتر: {chars:,}")
                print(f"  - تعداد سند: {len(docs)}")
                
            except Exception as e:
                print(f"✗ خطا در بارگذاری {file_path}: {e}")
        
        if documents:
            total_mb = total_size / (1024 * 1024)
            total_chars = sum(len(doc.page_content) for doc in documents)
            print(f"\n📊 خلاصه:")
            print(f"  - تعداد کل فایل‌ها: {len([f for f in file_paths if os.path.exists(f)])}")
            print(f"  - حجم کل: {total_mb:.2f} MB")
            print(f"  - تعداد کل کاراکتر: {total_chars:,}")
            print(f"  - تعداد کل اسناد: {len(documents)}")
        
        return documents
    
    def load_texts(self, texts, metadata_list=None):
        """
        بارگذاری اسناد مستقیماً از متن (بدون فایل)
        
        Args:
            texts: لیست متن‌ها یا یک رشته متنی
            metadata_list: لیست metadata برای هر متن (اختیاری)
        
        Returns:
            لیست اسناد
        """
        # تبدیل به لیست در صورت نیاز
        if isinstance(texts, str):
            texts = [texts]
        
        documents = []
        for i, text in enumerate(texts):
            metadata = metadata_list[i] if metadata_list and i < len(metadata_list) else {}
            if not metadata:
                metadata = {"source": f"text_{i+1}"}
            doc = Document(page_content=text, metadata=metadata)
            documents.append(doc)
        
        total_chars = sum(len(doc.page_content) for doc in documents)
        print(f"✓ {len(documents)} متن بارگذاری شد")
        print(f"  - تعداد کل کاراکتر: {total_chars:,}")
        
        return documents
    
    def split_documents(self, documents, chunk_size=1000, chunk_overlap=200):
        """
        تقسیم اسناد به قطعات کوچکتر
        
        Args:
            documents: لیست اسناد
            chunk_size: اندازه هر قطعه
            chunk_overlap: همپوشانی بین قطعات
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        splits = text_splitter.split_documents(documents)
        print(f"✓ اسناد به {len(splits)} قطعه تقسیم شدند")
        return splits
    
    def create_vectorstore(self, documents, persist_directory="./faiss_db"):
        """
        ایجاد vector store از اسناد
        
        Args:
            documents: لیست اسناد (یا قطعات اسناد)
            persist_directory: مسیر ذخیره vector store
        """
        try:
            self.vectorstore = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings,
            )
            self.vectorstore.save_local(persist_directory)
            print(f"✓ Vector store در {persist_directory} ایجاد شد")
            return self.vectorstore
        except Exception as e:
            # مدیریت خطاهای رایج OpenAI
            error_msg = str(e)
            if "insufficient_quota" in error_msg or "429" in error_msg or "RateLimitError" in error_msg:
                raise ValueError(
                    "⚠️  خطا: سقف مصرف (quota) API key تمام شده است!\n\n"
                    "برای ایجاد embeddings نیاز به OpenAI API key با quota است.\n\n"
                    "راه‌حل:\n"
                    "1. به https://platform.openai.com/account/billing بروید\n"
                    "2. credit یا subscription اضافه کنید\n"
                    "3. یا از یک API key جدید استفاده کنید\n\n"
                    "برای دریافت API key جدید:\n"
                    "https://platform.openai.com/api-keys"
                )
            elif "unsupported_country" in error_msg or "403" in error_msg:
                raise ValueError(
                    "⚠️  خطا: منطقه جغرافیایی شما پشتیبانی نمی‌شود!\n\n"
                    "لطفاً از VPN استفاده کنید یا API key دیگری امتحان کنید."
                )
            else:
                raise
    
    def load_vectorstore(self, persist_directory="./faiss_db"):
        """
        بارگذاری vector store از دیسک
        
        Args:
            persist_directory: مسیر vector store
        """
        self.vectorstore = FAISS.load_local(
            persist_directory,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        print(f"✓ Vector store از {persist_directory} بارگذاری شد")
        return self.vectorstore
    
    def setup_qa_chain(self, custom_prompt=None):
        """
        تنظیم زنجیره پرسش و پاسخ
        
        Args:
            custom_prompt: پرامپت سفارشی (اختیاری)
        """
        if not self.vectorstore:
            raise ValueError("ابتدا باید vector store را ایجاد کنید!")
        
        # پرامپت پیش‌فرض - بهبود یافته برای تحلیل عمیق
        if custom_prompt is None:
            template = """شما یک دستیار هوشمند هستید که باید به سوالات با استفاده از اطلاعات ارائه شده پاسخ دهید.

**دستورالعمل‌های مهم:**
1. از اطلاعات زیر به عنوان منبع اصلی استفاده کن، اما تحلیل عمیق و جامع انجام بده
2. پاسخ را به صورت تحلیلی و کامل بده، نه فقط کپی کردن متن
3. ارتباطات، مفاهیم و نکات مهم را توضیح بده
4. اگر اطلاعات کافی نیست، از دانش عمومی خودت استفاده کن (اما مشخص کن که کدام بخش از دانش عمومی است)
5. پاسخ را به صورت ساختاریافته و واضح ارائه بده
6. اگر سوال نیاز به تحلیل یا مقایسه دارد، حتماً انجام بده

**اطلاعات از متن:**
{context}

**سوال کاربر:**
{question}

**پاسخ تحلیلی و جامع:**"""
            custom_prompt = PromptTemplate(
                template=template,
                input_variables=["context", "question"]
            )
        
        # ایجاد retriever - افزایش تعداد اسناد برای تحلیل بهتر
        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": 5}  # بازیابی 5 سند مرتبط برای تحلیل جامع‌تر
        )
        
        # ایجاد زنجیره QA
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": custom_prompt},
            return_source_documents=True
        )
        
        print("✓ زنجیره پرسش و پاسخ آماده است")
        return self.qa_chain
    
    def query(self, question):
        """
        پرسیدن سوال و دریافت پاسخ
        
        Args:
            question: سوال کاربر
            
        Returns:
            پاسخ و اسناد منبع
        """
        if not self.qa_chain:
            raise ValueError("ابتدا باید زنجیره QA را تنظیم کنید!")

        try:
            result = self.qa_chain({"query": question})
            return {
                "answer": result["result"],
                "source_documents": result["source_documents"],
            }
        except Exception as e:
            msg = str(e)
            if "insufficient_quota" in msg or "RateLimitError" in msg:
                friendly = (
                    "سقف مصرف (quota) این API key در OpenAI تمام شده است.\n"
                    "لطفاً در پنل OpenAI بخش Billing را بررسی کنید یا از API key دیگری استفاده کنید."
                )
                return {"answer": friendly, "source_documents": []}
            elif "unsupported_country_region_territory" in msg:
                friendly = (
                    "OpenAI کشور / منطقه فعلی اتصال شما را پشتیبانی نمی‌کند.\n"
                    "برای استفاده باید از VPN/Proxy به یک کشور پشتیبانی‌شده متصل شوید."
                )
                return {"answer": friendly, "source_documents": []}
            else:
                raise


def main():
    """
    مثال استفاده از RAG
    """
    print("=" * 60)
    print("مثال RAG (Retrieval-Augmented Generation)")
    print("=" * 60)
    
    # ایجاد نمونه RAG
    rag = SimpleRAG()
    
    # ایجاد فایل نمونه برای تست
    sample_text = """
    هوش مصنوعی (AI) شاخه‌ای از علوم کامپیوتر است که به ساخت سیستم‌های هوشمند می‌پردازد.
    یادگیری ماشین (Machine Learning) زیرمجموعه‌ای از هوش مصنوعی است که به کامپیوترها 
    امکان یادگیری از داده‌ها را می‌دهد.
    
    RAG یا Retrieval-Augmented Generation یک تکنیک پیشرفته است که برای بهبود پاسخ‌های 
    مدل‌های زبانی استفاده می‌شود. در این روش، ابتدا اطلاعات مرتبط از یک پایگاه دانش 
    بازیابی می‌شود و سپس از این اطلاعات برای تولید پاسخ استفاده می‌شود.
    
    LangChain یک فریمورک قدرتمند برای ساخت اپلیکیشن‌های مبتنی بر LLM است که ابزارهای 
    زیادی برای کار با RAG فراهم می‌کند.
    """
    
    # ذخیره متن نمونه
    sample_file = "sample_documents.txt"
    with open(sample_file, "w", encoding="utf-8") as f:
        f.write(sample_text)
    print(f"\n✓ فایل نمونه {sample_file} ایجاد شد")
    
    # بارگذاری اسناد
    print("\n📚 بارگذاری اسناد...")
    documents = rag.load_documents([sample_file])
    
    # تقسیم اسناد
    print("\n✂️  تقسیم اسناد...")
    splits = rag.split_documents(documents)
    
    # ایجاد vector store
    print("\n🔍 ایجاد vector store...")
    rag.create_vectorstore(splits)
    
    # تنظیم زنجیره QA
    print("\n⚙️  تنظیم زنجیره پرسش و پاسخ...")
    rag.setup_qa_chain()
    
    # پرسیدن سوالات
    print("\n" + "=" * 60)
    print("پرسش و پاسخ:")
    print("=" * 60)
    
    questions = [
        "هوش مصنوعی چیست؟",
        "RAG چگونه کار می‌کند؟",
        "LangChain چه کاربردی دارد؟"
    ]
    
    for question in questions:
        print(f"\n❓ سوال: {question}")
        result = rag.query(question)
        print(f"💡 پاسخ: {result['answer']}")
        print(f"📄 تعداد اسناد منبع: {len(result['source_documents'])}")
        print("-" * 60)
    
    # تمیز کردن فایل نمونه
    if os.path.exists(sample_file):
        os.remove(sample_file)
        print(f"\n✓ فایل نمونه {sample_file} حذف شد")


if __name__ == "__main__":
    main()
