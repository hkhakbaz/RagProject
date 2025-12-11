# راهنمای استفاده از چندین فایل با حجم زیاد

## ✅ آیا می‌توانم چند فایل استفاده کنم؟

**بله!** سیستم از چندین فایل پشتیبانی می‌کند. می‌توانید 10+ فایل را همزمان استفاده کنید.

## 📊 محدودیت‌های حجم

### محدودیت‌های عملی:

1. **حجم فایل‌ها:**
   - **توصیه شده:** تا 50-100 MB در مجموع
   - **حداکثر عملی:** تا 500 MB (بسته به RAM سیستم)
   - **برای فایل‌های بزرگتر:** باید chunk_size را افزایش دهید

2. **تعداد فایل‌ها:**
   - **هیچ محدودیت سخت‌افزاری نیست**
   - می‌توانید 10، 20، 50+ فایل استفاده کنید
   - فقط زمان پردازش بیشتر می‌شود

3. **Token Limits (OpenAI):**
   - **Embedding:** محدودیت خاصی ندارد (می‌توانید میلیون‌ها token embed کنید)
   - **Query:** در هر سوال، 5 chunk (اسناد) بازیابی می‌شود
   - **GPT-3.5-turbo:** حداکثر 16,385 token در هر درخواست

## 💰 هزینه (OpenAI API):

- **Embedding:** ~$0.0001 به ازای هر 1K token
- **GPT-3.5-turbo:** ~$0.0015 به ازای هر 1K token در input
- **مثال:** یک کتاب 100,000 کلمه ≈ 130K token ≈ $0.013 برای embedding

## 📝 نحوه استفاده

### روش 1: استفاده از چند فایل

```python
from tsetRag import SimpleRAG

rag = SimpleRAG()

# لیست فایل‌های خود را اینجا قرار دهید
book_files = [
    "book1.txt",
    "book2.txt",
    "book3.txt",
    # ... می‌توانید تا 10+ فایل اضافه کنید
]

# بارگذاری همه فایل‌ها
documents = rag.load_documents(book_files)

# تقسیم به قطعات (برای فایل‌های بزرگ، chunk_size را افزایش دهید)
chunk_size = 1500  # برای فایل‌های بزرگتر
splits = rag.split_documents(documents, chunk_size=chunk_size, chunk_overlap=200)

# ایجاد vector store
rag.create_vectorstore(splits, persist_directory="./multi_book_db")

# تنظیم QA chain
rag.setup_qa_chain()

# پرسیدن سوال
result = rag.query("سوال شما")
print(result['answer'])
```

### روش 2: استفاده از فایل مثال

فایل `example_multiple_books.py` را اجرا کنید:

```bash
python example_multiple_books.py
```

در این فایل، لیست فایل‌های خود را در متغیر `book_files` قرار دهید.

## ⚙️ تنظیمات برای فایل‌های بزرگ

### برای فایل‌های کوچک (< 5 MB):
```python
splits = rag.split_documents(documents, chunk_size=1000, chunk_overlap=200)
```

### برای فایل‌های متوسط (5-20 MB):
```python
splits = rag.split_documents(documents, chunk_size=1500, chunk_overlap=200)
```

### برای فایل‌های بزرگ (20-100 MB):
```python
splits = rag.split_documents(documents, chunk_size=2000, chunk_overlap=300)
```

### برای فایل‌های خیلی بزرگ (> 100 MB):
```python
splits = rag.split_documents(documents, chunk_size=3000, chunk_overlap=400)
```

## ⏱️ زمان پردازش

- **فایل کوچک (1 MB):** ~30 ثانیه
- **فایل متوسط (10 MB):** ~3-5 دقیقه
- **فایل بزرگ (50 MB):** ~15-20 دقیقه
- **چند فایل (10 فایل × 5 MB):** ~10-15 دقیقه

## 💡 نکات مهم

1. **ذخیره vector store:** بعد از اولین بار، vector store ذخیره می‌شود و دفعات بعد سریع‌تر است
2. **استفاده مجدد:** اگر فایل‌ها تغییر نکرده‌اند، نیازی به ساخت مجدد vector store نیست
3. **RAM:** برای فایل‌های خیلی بزرگ (> 100 MB)، حداقل 8 GB RAM توصیه می‌شود
4. **Credit:** مطمئن شوید که credit کافی در OpenAI دارید

## 🔍 مثال عملی

فرض کنید 10 کتاب دارید، هر کدام 5 MB:

```python
from tsetRag import SimpleRAG

rag = SimpleRAG()

# لیست 10 کتاب
books = [f"book_{i}.txt" for i in range(1, 11)]

# بارگذاری (≈ 50 MB کل)
documents = rag.load_documents(books)

# تقسیم (برای 50 MB، chunk_size=1500 مناسب است)
splits = rag.split_documents(documents, chunk_size=1500, chunk_overlap=200)

# ایجاد vector store (≈ 5-10 دقیقه)
rag.create_vectorstore(splits, persist_directory="./books_db")

# تنظیم QA
rag.setup_qa_chain()

# حالا می‌توانید از همه 10 کتاب سوال بپرسید!
result = rag.query("موضوعات اصلی همه کتاب‌ها چیست؟")
print(result['answer'])
```

## ❓ سوالات متداول

**Q: آیا می‌توانم PDF استفاده کنم؟**
A: فعلاً فقط فایل‌های `.txt` پشتیبانی می‌شود. برای PDF باید ابتدا به متن تبدیل کنید.

**Q: آیا می‌توانم فایل‌های Word استفاده کنم؟**
A: فعلاً فقط `.txt`. باید ابتدا به `.txt` تبدیل کنید.

**Q: آیا می‌توانم مستقیماً متن بدهم (بدون فایل)؟**
A: بله! از متد `load_texts()` استفاده کنید (در نسخه جدید اضافه شده).

**Q: آیا می‌توانم فایل‌های خیلی بزرگ (> 500 MB) استفاده کنم؟**
A: تکنیکاً بله، اما زمان پردازش و هزینه API زیاد می‌شود. بهتر است فایل‌ها را به بخش‌های کوچکتر تقسیم کنید.


