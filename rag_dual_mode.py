"""
RAG با دو حالت:
1. حالت ساده: فقط بازیابی و نمایش متن (بدون استفاده از OpenAI API - رایگان)
2. حالت تحلیلی: تحلیل با OpenAI (استفاده از API - هزینه دارد)
"""

import sys
import io
import os

# تنظیم encoding برای Windows console
if sys.platform == 'win32':
    try:
        os.system('chcp 65001 >nul 2>&1')
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleOutputCP(65001)
        kernel32.SetConsoleCP(65001)
    except:
        pass
    
    if sys.stdout.encoding != 'utf-8':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
    if sys.stderr.encoding != 'utf-8':
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True)

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import glob
import re
import json
import hashlib


def get_files_fingerprint(file_paths):
    """
    ایجاد اثر انگشت از فایل‌ها برای تشخیص تغییرات
    بر اساس: نام فایل، حجم، و زمان آخرین تغییر
    """
    fingerprint_data = []
    for file_path in sorted(file_paths):
        if os.path.exists(file_path):
            stat = os.stat(file_path)
            fingerprint_data.append({
                "path": os.path.abspath(file_path),
                "size": stat.st_size,
                "mtime": stat.st_mtime
            })
    
    # تبدیل به JSON و هش کردن
    data_str = json.dumps(fingerprint_data, sort_keys=True)
    return hashlib.md5(data_str.encode()).hexdigest()


def check_database_valid(persist_directory, current_files):
    """
    بررسی اینکه آیا دیتابیس موجود هنوز معتبر است یا نیاز به بازسازی دارد
    
    Returns:
        (is_valid, reason)
    """
    # بررسی وجود پوشه دیتابیس
    if not os.path.exists(persist_directory):
        return False, "پوشه دیتابیس وجود ندارد"
    
    # بررسی وجود فایل‌های FAISS
    index_file = os.path.join(persist_directory, "index.faiss")
    pkl_file = os.path.join(persist_directory, "index.pkl")
    if not os.path.exists(index_file) or not os.path.exists(pkl_file):
        return False, "فایل‌های دیتابیس ناقص هستند"
    
    # بررسی فایل fingerprint
    fingerprint_file = os.path.join(persist_directory, "files_fingerprint.json")
    if not os.path.exists(fingerprint_file):
        return False, "اطلاعات فایل‌ها ذخیره نشده (نسخه قدیمی)"
    
    # خواندن fingerprint ذخیره شده
    try:
        with open(fingerprint_file, 'r', encoding='utf-8') as f:
            saved_data = json.load(f)
        saved_fingerprint = saved_data.get("fingerprint", "")
        saved_files = saved_data.get("files", [])
    except:
        return False, "خطا در خواندن اطلاعات فایل‌ها"
    
    # محاسبه fingerprint فعلی
    current_fingerprint = get_files_fingerprint(current_files)
    
    # مقایسه
    if saved_fingerprint != current_fingerprint:
        # پیدا کردن تغییرات
        current_abs = set(os.path.abspath(f) for f in current_files if os.path.exists(f))
        saved_abs = set(saved_files)
        
        added = current_abs - saved_abs
        removed = saved_abs - current_abs
        
        changes = []
        if added:
            changes.append(f"فایل جدید: {len(added)}")
        if removed:
            changes.append(f"فایل حذف شده: {len(removed)}")
        if not added and not removed:
            changes.append("محتوای فایل‌ها تغییر کرده")
        
        return False, " | ".join(changes)
    
    return True, "دیتابیس به‌روز است"


class DualModeRAG:
    def __init__(self, mode="simple", openai_api_key=None):
        """
        RAG با دو حالت
        
        Args:
            mode: "simple" (فقط بازیابی متن - رایگان) یا "analytical" (تحلیل با OpenAI - هزینه دارد)
            openai_api_key: کلید API OpenAI (فقط برای حالت analytical نیاز است)
        """
        self.mode = mode.lower()
        
        if self.mode not in ["simple", "analytical"]:
            raise ValueError('mode باید "simple" یا "analytical" باشد')
        
        # بارگذاری متغیرهای محیطی
        load_dotenv()
        
        if self.mode == "analytical":
            # برای حالت تحلیلی، نیاز به OpenAI API key داریم
            if openai_api_key:
                os.environ["OPENAI_API_KEY"] = openai_api_key
            
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError(
                    "⚠️  برای حالت تحلیلی نیاز به OPENAI_API_KEY است.\n"
                    "لطفاً در فایل .env تنظیم کنید یا به صورت پارامتر ارسال کنید."
                )
            
            try:
                print("🔄 در حال اتصال به OpenAI...")
                self.embeddings = OpenAIEmbeddings(openai_api_key=api_key)
                self.llm = ChatOpenAI(
                    temperature=0.3,
                    model="gpt-3.5-turbo",
                    openai_api_key=api_key,
                )
                print("✅ اتصال به OpenAI برقرار شد (حالت تحلیلی)")
            except Exception as e:
                error_msg = str(e)
                if "insufficient_quota" in error_msg or "429" in error_msg:
                    raise ValueError(
                        "⚠️  سقف مصرف (quota) API key تمام شده است!\n"
                        "لطفاً به https://platform.openai.com/account/billing بروید و credit اضافه کنید."
                    )
                else:
                    raise RuntimeError(f"خطا در اتصال به OpenAI: {e}")
        else:
            # حالت ساده: فقط از embeddings استفاده می‌کنیم (خیلی ارزان)
            # هزینه embeddings: حدود $0.0001 برای هر 1000 توکن (تقریباً رایگان)
            # اما از LLM استفاده نمی‌کنیم (صرفه‌جویی اصلی اینجاست)
            if openai_api_key:
                os.environ["OPENAI_API_KEY"] = openai_api_key
            
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError(
                    "⚠️  برای ایجاد vector store نیاز به OPENAI_API_KEY است.\n"
                    "نکته: هزینه embeddings بسیار ناچیز است (حدود $0.0001 برای هر 1000 توکن)"
                )
            
            try:
                print("🔄 در حال اتصال به OpenAI (فقط برای embeddings)...")
                self.embeddings = OpenAIEmbeddings(openai_api_key=api_key)
                self.llm = None  # در حالت ساده از LLM استفاده نمی‌کنیم
                print("✅ حالت ساده فعال شد")
                print("   💰 صرفه‌جویی: بدون استفاده از GPT برای پاسخ‌ها")
                print("   📊 هزینه embeddings: ~$0.0001 برای هر 1000 توکن")
            except Exception as e:
                error_msg = str(e)
                if "insufficient_quota" in error_msg or "429" in error_msg:
                    raise ValueError(
                        "⚠️  سقف مصرف (quota) API key تمام شده است!"
                    )
                else:
                    raise RuntimeError(f"خطا در اتصال به OpenAI: {e}")
        
        self.vectorstore = None
        self.qa_chain = None
    
    def load_documents(self, file_paths):
        """بارگذاری اسناد از فایل‌های متنی و PDF"""
        if isinstance(file_paths, str):
            file_paths = [file_paths]
        
        documents = []
        total_size = 0
        pdf_count = 0
        txt_count = 0
        
        for file_path in file_paths:
            try:
                if not os.path.exists(file_path):
                    print(f"⚠️  فایل پیدا نشد: {file_path}")
                    continue
                
                file_size = os.path.getsize(file_path)
                total_size += file_size
                file_size_mb = file_size / (1024 * 1024)
                
                # تشخیص نوع فایل و استفاده از loader مناسب
                file_ext = os.path.splitext(file_path)[1].lower()
                
                if file_ext == '.pdf':
                    # بارگذاری PDF با دقت بالا
                    loader = PyPDFLoader(file_path)
                    docs = loader.load()
                    
                    # پاکسازی و بهبود متن PDF
                    for doc in docs:
                        content = doc.page_content
                        
                        # حذف فاصله‌های اضافی و خطوط خالی متوالی
                        content = '\n'.join(line.strip() for line in content.split('\n') if line.strip())
                        
                        # اصلاح فاصله‌های اضافی بین کلمات
                        content = re.sub(r' +', ' ', content)
                        
                        # اصلاح خطوط جدید متوالی
                        content = re.sub(r'\n{3,}', '\n\n', content)
                        
                        # حذف کاراکترهای کنترلی غیرضروری
                        content = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', content)
                        
                        doc.page_content = content
                        
                        # اضافه کردن شماره صفحه به metadata
                        if 'page' in doc.metadata:
                            doc.metadata['page_number'] = doc.metadata['page'] + 1
                        doc.metadata['file_type'] = 'pdf'
                        doc.metadata['source_file'] = os.path.basename(file_path)
                    
                    documents.extend(docs)
                    pdf_count += 1
                    pages = len(docs)
                    chars = sum(len(doc.page_content) for doc in docs)
                    print(f"✓ 📕 PDF: {file_path} ({file_size_mb:.2f} MB, {pages} صفحه, {chars:,} کاراکتر)")
                    
                elif file_ext in ['.txt', '.text', '.md', '.rst']:
                    # بارگذاری فایل متنی
                    loader = TextLoader(file_path, encoding='utf-8')
                    docs = loader.load()
                    
                    # اضافه کردن metadata
                    for doc in docs:
                        doc.metadata['file_type'] = 'text'
                        doc.metadata['source_file'] = os.path.basename(file_path)
                    
                    documents.extend(docs)
                    txt_count += 1
                    chars = sum(len(doc.page_content) for doc in docs)
                    print(f"✓ 📄 متن: {file_path} ({file_size_mb:.2f} MB, {chars:,} کاراکتر)")
                    
                else:
                    # تلاش برای خواندن به عنوان متن
                    try:
                        loader = TextLoader(file_path, encoding='utf-8')
                        docs = loader.load()
                        documents.extend(docs)
                        txt_count += 1
                        chars = sum(len(doc.page_content) for doc in docs)
                        print(f"✓ 📄 فایل: {file_path} ({file_size_mb:.2f} MB, {chars:,} کاراکتر)")
                    except:
                        print(f"⚠️  فرمت ناشناخته: {file_path}")
                        continue
                
            except Exception as e:
                print(f"✗ خطا در بارگذاری {file_path}: {e}")
        
        if documents:
            total_mb = total_size / (1024 * 1024)
            total_chars = sum(len(doc.page_content) for doc in documents)
            print(f"\n📊 خلاصه: {pdf_count} PDF + {txt_count} متنی = {pdf_count + txt_count} فایل")
            print(f"   حجم کل: {total_mb:.2f} MB، {total_chars:,} کاراکتر")
        
        return documents
    
    def split_documents(self, documents, chunk_size=1200, chunk_overlap=250):
        """
        تقسیم اسناد به قطعات کوچکتر، به صورت پاراگراف‌محور

        نکات:
        - اولویت با جدا کردن روی دو اینتر (پاراگراف) است
        - اگر نشد، روی یک اینتر، بعد روی فاصله و در نهایت روی کاراکترها می‌شکند
        - اندازه پیش‌فرض کمی بزرگ‌تر است تا هر چانک چند پاراگراف را پوشش دهد
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )
        splits = text_splitter.split_documents(documents)
        print(f"✓ اسناد به {len(splits)} قطعه تقسیم شدند "
              f"(chunk_size={chunk_size}, overlap={chunk_overlap})")
        return splits
    
    def create_vectorstore(self, documents, persist_directory="./dual_mode_db", source_files=None, batch_size=100):
        """
        ایجاد vector store از اسناد - به صورت دسته‌ای برای جلوگیری از خطای token limit
        
        Args:
            documents: لیست اسناد
            persist_directory: مسیر ذخیره
            source_files: فایل‌های منبع
            batch_size: تعداد اسناد در هر دسته (پیش‌فرض: 100)
        """
        try:
            total_docs = len(documents)
            print(f"📊 تعداد کل قطعات: {total_docs}")
            
            if total_docs == 0:
                raise ValueError("هیچ سندی برای پردازش وجود ندارد!")
            
            # پردازش دسته‌ای برای جلوگیری از خطای token limit
            if total_docs <= batch_size:
                # اگر تعداد کم است، یکجا پردازش کن
                self.vectorstore = FAISS.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                )
            else:
                # پردازش دسته‌ای
                print(f"🔄 پردازش دسته‌ای ({batch_size} قطعه در هر دسته)...")
                
                # دسته اول
                first_batch = documents[:batch_size]
                self.vectorstore = FAISS.from_documents(
                    documents=first_batch,
                    embedding=self.embeddings,
                )
                print(f"   ✓ دسته 1/{(total_docs + batch_size - 1) // batch_size} پردازش شد")
                
                # بقیه دسته‌ها
                batch_num = 2
                for i in range(batch_size, total_docs, batch_size):
                    batch = documents[i:i + batch_size]
                    batch_vectorstore = FAISS.from_documents(
                        documents=batch,
                        embedding=self.embeddings,
                    )
                    # ادغام با vectorstore اصلی
                    self.vectorstore.merge_from(batch_vectorstore)
                    print(f"   ✓ دسته {batch_num}/{(total_docs + batch_size - 1) // batch_size} پردازش شد")
                    batch_num += 1
            
            self.vectorstore.save_local(persist_directory)
            
            # ذخیره fingerprint فایل‌ها برای تشخیص تغییرات
            if source_files:
                fingerprint = get_files_fingerprint(source_files)
                fingerprint_data = {
                    "fingerprint": fingerprint,
                    "files": [os.path.abspath(f) for f in source_files if os.path.exists(f)],
                    "created_at": str(os.path.getmtime(persist_directory))
                }
                fingerprint_file = os.path.join(persist_directory, "files_fingerprint.json")
                with open(fingerprint_file, 'w', encoding='utf-8') as f:
                    json.dump(fingerprint_data, f, ensure_ascii=False, indent=2)
            
            print(f"✓ Vector store در {persist_directory} ایجاد شد")
            return self.vectorstore
        except Exception as e:
            error_msg = str(e)
            if "insufficient_quota" in error_msg or "429" in error_msg:
                raise ValueError(
                    "⚠️  خطا: سقف مصرف (quota) API key تمام شده است!"
                )
            elif "max_tokens" in error_msg:
                raise ValueError(
                    f"⚠️  خطای محدودیت توکن! سایز chunk را کمتر کنید یا batch_size را کاهش دهید.\n{error_msg}"
                )
            else:
                raise
    
    def load_vectorstore(self, persist_directory="./dual_mode_db"):
        """بارگذاری vector store از دیسک"""
        self.vectorstore = FAISS.load_local(
            persist_directory,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        print(f"✓ Vector store از {persist_directory} بارگذاری شد")
        return self.vectorstore
    
    def setup_qa_chain(self):
        """تنظیم زنجیره پرسش و پاسخ (فقط برای حالت تحلیلی)"""
        if self.mode != "analytical":
            print("⚠️  setup_qa_chain فقط برای حالت تحلیلی است")
            return None
        
        if not self.vectorstore:
            raise ValueError("ابتدا باید vector store را ایجاد کنید!")
        
        if not self.llm:
            raise ValueError("LLM برای حالت تحلیلی تنظیم نشده است!")
        
        # پرامپت تحلیلی (تقویت شده برای پاسخ‌های دقیق‌تر و کمتر کلی)
        template = """شما یک دستیار هوشمند فارسی‌زبان هستید که باید فقط بر اساس اطلاعات ارائه‌شده
و دانش عمومی خود، به سوال پاسخ تحلیلی و مرحله‌به‌مرحله بدهید.

**دستورالعمل‌های مهم (حتماً رعایت کن):**
1. ابتدا در ۲ تا ۳ جمله، یک پاسخ کوتاه و مستقیم به سوال بده (خلاصهٔ نتیجه).
2. سپس به صورت شماره‌گذاری‌شده (۱، ۲، ۳، …) مراحل استدلال خود را توضیح بده.
3. اگر در متن مثال یا بخش مرتبطی وجود دارد، حتماً یک یا دو نقل‌قول کوتاه (۱–۲ جمله‌ای) از همان متن بیاور
   و توضیح بده چرا آن بخش به سوال مرتبط است.
4. اگر جواب دقیق در متن وجود ندارد، صریح بگو «در متن به‌طور مستقیم به این سوال جواب داده نشده»
   و بعد، در حد دانش عمومی خودت یک توضیح محتاطانه بده.
5. اگر سوال مبهم است، در جواب اشاره کن که سوال مبهم است و پیشنهاد بده سوال چگونه می‌تواند دقیق‌تر پرسیده شود.
6. از تکرار جملات کلی و مبهم خودداری کن و تا حد امکان به جزئیات مشخص، مثال و نکات کلیدی اشاره کن.

**اطلاعات از متن (context):**
{context}

**سوال کاربر:**
{question}

اکنون طبق دستورالعمل‌های بالا، یک پاسخ ساختاریافته و تحلیلی بنویس."""
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        # k را کمی بالاتر می‌گیریم تا متن بیشتری برای تحلیل در اختیار مدل باشد
        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": 8}
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True
        )
        
        print("✓ زنجیره پرسش و پاسخ (تحلیلی) آماده است")
        return self.qa_chain
    
    def query(self, question, num_results=5):
        """
        پرسیدن سوال و دریافت پاسخ
        
        Args:
            question: سوال کاربر
            num_results: تعداد نتایج برای حالت ساده (پیش‌فرض: 5)
        
        Returns:
            برای حالت ساده: {"texts": [...], "sources": [...]}
            برای حالت تحلیلی: {"answer": "...", "source_documents": [...]}
        """
        if not self.vectorstore:
            raise ValueError("ابتدا باید vector store را ایجاد یا بارگذاری کنید!")
        
        if self.mode == "simple":
            # حالت ساده: فقط بازیابی و نمایش متن (بدون LLM - رایگان)
            retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": num_results}
            )
            
            docs = retriever.get_relevant_documents(question)
            
            texts = [doc.page_content for doc in docs]
            # نمایش منبع با شماره صفحه برای PDF
            sources = []
            for doc in docs:
                source = doc.metadata.get("source_file", doc.metadata.get("source", "نامشخص"))
                if doc.metadata.get("file_type") == "pdf" and "page_number" in doc.metadata:
                    source = f"{source} (صفحه {doc.metadata['page_number']})"
                sources.append(source)
            
            return {
                "texts": texts,
                "sources": sources,
                "num_results": len(texts)
            }
        
        else:
            # حالت تحلیلی: استفاده از LLM برای تحلیل (هزینه دارد)
            if not self.qa_chain:
                raise ValueError("ابتدا باید setup_qa_chain() را فراخوانی کنید!")
            
            try:
                result = self.qa_chain({"query": question})
                return {
                    "answer": result["result"],
                    "source_documents": result["source_documents"],
                }
            except Exception as e:
                msg = str(e)
                if "insufficient_quota" in msg or "RateLimitError" in msg:
                    raise ValueError(
                        "⚠️  سقف مصرف (quota) API key تمام شده است!"
                    )
                else:
                    raise


def main():
    print("=" * 60)
    print("RAG با دو حالت: ساده (رایگان) و تحلیلی (با OpenAI)")
    print("=" * 60)
    
    # انتخاب حالت
    print("\nلطفاً حالت را انتخاب کنید:")
    print("1. حالت ساده (فقط بازیابی متن - رایگان برای پاسخ‌ها)")
    print("2. حالت تحلیلی (تحلیل با OpenAI - هزینه دارد)")
    
    choice = input("\nانتخاب شما (1 یا 2): ").strip()
    
    if choice == "1":
        mode = "simple"
        print("\n✅ حالت ساده انتخاب شد")
        print("   - فقط متن‌های مرتبط نمایش داده می‌شود")
        print("   - بدون استفاده از LLM برای پاسخ‌ها (رایگان)")
        print("   - فقط برای ایجاد vector store از OpenAI استفاده می‌شود")
    elif choice == "2":
        mode = "analytical"
        print("\n✅ حالت تحلیلی انتخاب شد")
        print("   - پاسخ‌های تحلیلی و جامع")
        print("   - استفاده از OpenAI GPT-3.5 (هزینه دارد)")
    else:
        print("✗ انتخاب نامعتبر!")
        return
    
    # ایجاد RAG
    try:
        rag = DualModeRAG(mode=mode)
    except ValueError as e:
        print(f"\n✗ {e}")
        return
    except Exception as e:
        print(f"\n✗ خطا: {e}")
        return
    
    # لیست فایل‌ها
    print("\n" + "=" * 60)
    print("بارگذاری فایل‌ها")
    print("=" * 60)
    
    # پیدا کردن همه فایل‌های متنی و PDF در پوشه فعلی
    txt_files = glob.glob("*.txt")
    pdf_files = glob.glob("*.pdf")
    md_files = glob.glob("*.md")
    
    # ترکیب همه فایل‌ها (به جز README)
    book_files = [f for f in txt_files + pdf_files + md_files 
                  if not f.lower().startswith('readme')]
    
    # بررسی وجود فایل‌ها
    existing_files = [f for f in book_files if os.path.exists(f)]
    
    db_directory = "./dual_mode_db"
    
    if existing_files:
        print(f"\n📁 فایل‌های پیدا شده:")
        for f in existing_files:
            ext = os.path.splitext(f)[1].lower()
            icon = "📕" if ext == ".pdf" else "📄"
            size_mb = os.path.getsize(f) / (1024 * 1024)
            print(f"   {icon} {f} ({size_mb:.2f} MB)")
    
    # بررسی هوشمند: آیا نیاز به ساخت مجدد دیتابیس هست؟
    need_rebuild = True
    
    if existing_files:
        is_valid, reason = check_database_valid(db_directory, existing_files)
        
        if is_valid:
            # دیتابیس موجود و به‌روز است
            print(f"\n✅ {reason}")
            print("🔄 در حال بارگذاری دیتابیس موجود...")
            try:
                rag.load_vectorstore(db_directory)
                if mode == "analytical":
                    rag.setup_qa_chain()
                need_rebuild = False
                print("✅ دیتابیس از کش بارگذاری شد (بدون مصرف API)")
            except Exception as e:
                print(f"⚠️  خطا در بارگذاری کش: {e}")
                print("🔄 در حال ساخت مجدد...")
                need_rebuild = True
        else:
            # نیاز به بازسازی
            print(f"\n🔄 نیاز به بازسازی دیتابیس: {reason}")
    
    if not existing_files:
        print("\n⚠️  هیچ فایلی پیدا نشد!")
        print("لطفاً فایل‌های متنی یا PDF را در پوشه پروژه قرار دهید.")
        
        # بررسی vector store موجود
        if os.path.exists(db_directory):
            use_existing = input("\nآیا می‌خواهید از vector store موجود استفاده کنید؟ (y/n): ").strip().lower()
            if use_existing == 'y':
                try:
                    rag.load_vectorstore(db_directory)
                    if mode == "analytical":
                        rag.setup_qa_chain()
                    print("\n✅ از vector store موجود استفاده شد")
                    need_rebuild = False
                except Exception as e:
                    print(f"\n✗ خطا در بارگذاری: {e}")
                    return
            else:
                return
        else:
            return
    
    elif need_rebuild:
        # بارگذاری و پردازش فایل‌ها
        try:
            print("\n📚 در حال بارگذاری فایل‌ها...")
            documents = rag.load_documents(existing_files)
            
            if not documents:
                print("\n✗ هیچ سندی بارگذاری نشد!")
                return
            
            # تقسیم اسناد
            print("\n✂️  تقسیم اسناد...")
            splits = rag.split_documents(documents, chunk_size=400, chunk_overlap=50)
            
            # ایجاد vector store (با ذخیره fingerprint)
            print("\n🔍 در حال ایجاد پایگاه داده...")
            rag.create_vectorstore(splits, persist_directory=db_directory, source_files=existing_files, batch_size=20)
            
            # تنظیم QA chain (فقط برای حالت تحلیلی)
            if mode == "analytical":
                print("\n⚙️  تنظیم سیستم تحلیلی...")
                rag.setup_qa_chain()
            
            print("\n✅ آماده است!")
            
        except Exception as e:
            print(f"\n✗ خطا: {e}")
            import traceback
            traceback.print_exc()
            return
    
    # پرسش و پاسخ
    print("\n" + "=" * 60)
    print("پرسش و پاسخ")
    print("=" * 60)
    
    if mode == "simple":
        print("\n💡 حالت ساده: متن‌های مرتبط نمایش داده می‌شود")
    else:
        print("\n💡 حالت تحلیلی: پاسخ‌های تحلیلی با OpenAI")
    
    print("برای خروج 'exit' یا 'quit' را تایپ کنید")
    print("=" * 60)
    
    while True:
        try:
            question = input("\n❓ سوال خود را بپرسید: ").strip()
            
            if question.lower() in ['exit', 'quit', 'خروج']:
                print("خداحافظ! 👋")
                break
            
            if not question:
                continue
            
            result = rag.query(question)
            
            if mode == "simple":
                # حالت ساده: نمایش متن‌های مرتبط
                print(f"\n📄 {result['num_results']} متن مرتبط پیدا شد:\n")
                for i, (text, source) in enumerate(zip(result['texts'], result['sources']), 1):
                    print(f"{'='*60}")
                    print(f"متن {i} (از: {source}):")
                    print(f"{'='*60}")
                    print(text[:500] + "..." if len(text) > 500 else text)
                    print()
            else:
                # حالت تحلیلی: نمایش پاسخ تحلیلی
                print(f"\n💡 پاسخ تحلیلی:\n{result['answer']}")
                print(f"\n📄 تعداد اسناد منبع: {len(result['source_documents'])}")
            
        except ValueError as e:
            print(f"\n✗ {e}")
        except KeyboardInterrupt:
            print("\n\nخداحافظ! 👋")
            break
        except Exception as e:
            print(f"\n✗ خطا: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()


