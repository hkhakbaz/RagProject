"""
مثال استفاده از RAG با چندین کتاب/فایل
این مثال نشان می‌دهد که چگونه می‌توانید چندین فایل را همزمان بارگذاری کنید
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

from tsetRag import SimpleRAG
import traceback

def main():
    print("=" * 60)
    print("مثال استفاده از RAG با چندین کتاب/فایل")
    print("=" * 60)
    
    # ایجاد نمونه RAG
    try:
        rag = SimpleRAG()
    except ValueError as e:
        print(f"\n✗ {e}")
        return
    except Exception as e:
        print(f"\n✗ خطا در اتصال: {e}")
        return
    
    # ============================================
    # لیست فایل‌های کتاب/متن که می‌خواهید استفاده کنید
    # ============================================
    # می‌توانید هر تعداد فایل که می‌خواهید اضافه کنید
    book_files = [
        "my_book.txt",  # فایل اول
        "my_book2.txt",  # فایل دوم
        # "book3.txt",  # فایل سوم
        # "book4.txt",  # فایل چهارم
        # ... می‌توانید تا 10+ فایل اضافه کنید
    ]
    
    # بررسی وجود فایل‌ها
    existing_files = []
    for file_path in book_files:
        if os.path.exists(file_path):
            existing_files.append(file_path)
            file_size = os.path.getsize(file_path) / (1024 * 1024)  # حجم به مگابایت
            print(f"✓ فایل پیدا شد: {file_path} ({file_size:.2f} MB)")
        else:
            print(f"⚠️  فایل پیدا نشد: {file_path}")
    
    if not existing_files:
        print("\n✗ هیچ فایلی پیدا نشد!")
        print("لطفاً حداقل یک فایل متنی در پوشه پروژه قرار دهید.")
        return
    
    print(f"\n📚 تعداد فایل‌های پیدا شده: {len(existing_files)}")
    
    # ============================================
    # بارگذاری و پردازش فایل‌ها
    # ============================================
    
    try:
        # بارگذاری همه فایل‌ها
        print("\n📚 در حال بارگذاری فایل‌ها...")
        documents = rag.load_documents(existing_files)
        
        # محاسبه حجم کل متن
        total_chars = sum(len(doc.page_content) for doc in documents)
        total_mb = total_chars / (1024 * 1024)
        print(f"✓ حجم کل متن: {total_chars:,} کاراکتر ({total_mb:.2f} MB)")
        
        # تقسیم اسناد به قطعات کوچکتر
        # برای فایل‌های بزرگ، می‌توانید chunk_size را افزایش دهید
        # پیشنهاد: برای کتاب‌های بزرگ (بیش از 1MB) از chunk_size=1000-2000 استفاده کنید
        chunk_size = 1000 if total_mb < 5 else 1500  # برای فایل‌های بزرگتر، chunk بزرگتر
        chunk_overlap = 200
        
        print(f"\n✂️  تقسیم اسناد به قطعات (chunk_size={chunk_size}, overlap={chunk_overlap})...")
        splits = rag.split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        
        print(f"✓ تعداد کل قطعات: {len(splits)}")
        
        # ایجاد vector store (ذخیره برای استفاده بعدی)
        print("\n🔍 در حال ایجاد پایگاه داده...")
        print("   (این مرحله ممکن است برای فایل‌های بزرگ چند دقیقه طول بکشد)")
        rag.create_vectorstore(splits, persist_directory="./multi_book_db")
        
        # تنظیم زنجیره پرسش و پاسخ
        print("\n⚙️  تنظیم سیستم پرسش و پاسخ...")
        rag.setup_qa_chain()
        
        print("\n✅ همه فایل‌ها با موفقیت پردازش شدند!")
        
    except ValueError as e:
        # خطاهای مربوط به API key یا quota
        print(f"\n✗ {e}")
        return
    except Exception as e:
        print(f"\n✗ خطای غیرمنتظره: {e}")
        traceback.print_exc()
        return
    
    # ============================================
    # پرسیدن سوالات از همه کتاب‌ها
    # ============================================
    print("\n" + "=" * 60)
    print("پرسش و پاسخ از همه کتاب‌ها:")
    print("=" * 60)
    
    # مثال سوالات
    questions = [
        "خلاصه‌ای از محتوای کتاب‌ها بده",
        "موضوعات اصلی که در کتاب‌ها مطرح شده چیست؟",
    ]
    
    for question in questions:
        print(f"\n❓ سوال: {question}")
        try:
            result = rag.query(question)
            print(f"💡 پاسخ:\n{result['answer']}")
            print(f"\n📄 تعداد اسناد منبع استفاده شده: {len(result['source_documents'])}")
        except Exception as e:
            print(f"✗ خطا: {e}")
        print("-" * 60)
    
    # ============================================
    # استفاده تعاملی
    # ============================================
    print("\n" + "=" * 60)
    print("حالت تعاملی:")
    print("می‌توانید سوالات خود را از همه کتاب‌ها بپرسید")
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
            print(f"\n💡 پاسخ:\n{result['answer']}")
            print(f"\n📄 تعداد اسناد منبع: {len(result['source_documents'])}")
            
        except ValueError as e:
            print(f"\n✗ {e}")
        except KeyboardInterrupt:
            print("\n\nخداحافظ! 👋")
            break
        except Exception as e:
            print(f"\n✗ خطا: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()


