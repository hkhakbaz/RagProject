# سیستم RAG (Retrieval-Augmented Generation)

این پروژه یک مثال ساده از سیستم RAG با استفاده از LangChain، FAISS و OpenAI است.

## ✨ ویژگی‌ها

- ✅ استفاده از OpenAI (ChatGPT / GPT-3.5) برای پاسخ‌های تحلیلی
- ✅ استفاده از FAISS برای جستجوی سریع در متن‌ها
- ✅ پشتیبانی از فارسی در اسناد و سوالات

## نصب وابستگی‌ها

```bash
pip install -r requirements.txt
```

**نکته:** در اولین اجرا، مدل‌های HuggingFace به صورت خودکار دانلود می‌شوند (حدود 500MB). این کار فقط یک بار انجام می‌شود.

## اجرای برنامه

### رفع مشکل نمایش فارسی در Windows

اگر متن فارسی به درستی نمایش داده نمی‌شود (حروف جدا یا چپ به راست):

1. **روش 1 (توصیه می‌شود):** از Windows Terminal یا PowerShell جدید استفاده کنید
2. **روش 2:** فونت Terminal را به 'Consolas' یا 'Courier New' تغییر دهید
3. **روش 3:** فایل `fix_farsi_display.py` را اجرا کنید:
   ```bash
   python fix_farsi_display.py
   ```

سپس برنامه اصلی را اجرا کنید:

```bash
python tsetRag.py
```

## توضیحات

این برنامه:
- اسناد متنی را بارگذاری می‌کند
- آن‌ها را به قطعات کوچکتر تقسیم می‌کند
- یک vector store با استفاده از FAISS ایجاد می‌کند
- از مدل‌های رایگان HuggingFace برای embeddings استفاده می‌کند
- به سوالات بر اساس محتوای اسناد پاسخ می‌دهد

## نیازمندی‌ها

- Python 3.9+
- اتصال اینترنت
- OpenAI API Key
- تمام وابستگی‌های موجود در `requirements.txt`

## تنظیم API Key

یک API key از OpenAI دریافت کنید و یکی از این روش‌ها را انجام دهید:

### روش 1: فایل `.env` (توصیه می‌شود)

فایل `.env` را در پوشه پروژه ایجاد کنید:

```env
OPENAI_API_KEY=sk-...\n```

### روش 2: متغیر محیطی

در PowerShell:

```powershell
$env:OPENAI_API_KEY="sk-..."
```

### روش 3: پاس دادن مستقیم در کد

```python
from tsetRag import SimpleRAG
rag = SimpleRAG(openai_api_key="sk-...")
```

## استفاده با کتاب یا متن‌های بزرگ

برای استفاده از کتاب یا متن‌های بزرگ:

### روش 1: استفاده از فایل متنی

```python
from tsetRag import SimpleRAG

# ایجاد نمونه RAG
rag = SimpleRAG()

# بارگذاری کتاب (فایل .txt)
documents = rag.load_documents(["my_book.txt"])

# تقسیم به قطعات (برای کتاب‌های بزرگ chunk_size را افزایش دهید)
splits = rag.split_documents(documents, chunk_size=1000, chunk_overlap=200)

# ایجاد vector store
rag.create_vectorstore(splits, persist_directory="./book_db")

# تنظیم زنجیره QA
rag.setup_qa_chain()

# پرسیدن سوال
result = rag.query("موضوع اصلی کتاب چیست؟")
print(result["answer"])
```

### روش 2: استفاده از مثال آماده

فایل `example_book.py` را اجرا کنید:

```bash
python example_book.py
```

این فایل یک مثال کامل از استفاده با کتاب را نشان می‌دهد.

## استفاده سفارشی

می‌توانید از کلاس `SimpleRAG` در کد خود استفاده کنید:

```python
from tsetRag import SimpleRAG

# ایجاد نمونه RAG
rag = SimpleRAG()

# بارگذاری اسناد
documents = rag.load_documents(["file1.txt", "file2.txt"])

# تقسیم اسناد
splits = rag.split_documents(documents)

# ایجاد vector store
rag.create_vectorstore(splits)

# تنظیم زنجیره QA
rag.setup_qa_chain()

# پرسیدن سوال
result = rag.query("سوال شما چیست؟")
print(result["answer"])
```

## نکات

- در اولین اجرا، دانلود مدل‌ها ممکن است چند دقیقه طول بکشد
- مدل‌ها در پوشه `~/.cache/huggingface/` ذخیره می‌شوند
- برای پاسخ‌های بهتر، می‌توانید از مدل‌های بزرگ‌تر HuggingFace استفاده کنید
