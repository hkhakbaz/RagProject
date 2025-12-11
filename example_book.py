"""
مثال استفاده از RAG با یک کتاب
این فایل نشان می‌دهد که چگونه می‌توانید متن یک کتاب را بارگذاری کنید و از آن سوال بپرسید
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
    print("مثال استفاده از RAG با کتاب")
    print("=" * 60)
    
    # ایجاد نمونه RAG
    rag = SimpleRAG()
    
    # ============================================
    # روش 1: استفاده از فایل متنی موجود
    # ============================================
    # اگر فایل کتاب شما به صورت .txt است، می‌توانید مستقیماً از آن استفاده کنید:
    # book_file = "my_book.txt"  # مسیر فایل کتاب خود را اینجا قرار دهید
    
    # ============================================
    # روش 2: ایجاد فایل از متن کتاب
    # ============================================
    # اگر متن کتاب را در یک متغیر دارید، می‌توانید آن را در فایل ذخیره کنید:
    book_text = """
    فصل اول: مقدمه
    
    هوش مصنوعی یکی از مهم‌ترین فناوری‌های قرن بیست و یکم است. این علم به ساخت 
    سیستم‌هایی می‌پردازد که می‌توانند مانند انسان فکر کنند و تصمیم بگیرند.
    
    یادگیری ماشین زیرمجموعه‌ای از هوش مصنوعی است که به کامپیوترها امکان یادگیری 
    از داده‌ها را می‌دهد بدون اینکه به صورت صریح برنامه‌نویسی شوند.
    
    فصل دوم: شبکه‌های عصبی
    
    شبکه‌های عصبی مصنوعی الهام گرفته از ساختار مغز انسان هستند. این شبکه‌ها از 
    لایه‌های متعددی از نورون‌ها تشکیل شده‌اند که با هم کار می‌کنند تا الگوهای 
    پیچیده را یاد بگیرند.
    
    عمیق‌ترین شبکه‌های عصبی می‌توانند میلیون‌ها پارامتر داشته باشند و برای 
    یادگیری نیاز به داده‌های زیادی دارند.
    
    فصل سوم: پردازش زبان طبیعی
    
    پردازش زبان طبیعی (NLP) شاخه‌ای از هوش مصنوعی است که به کامپیوترها امکان 
    درک و تولید زبان انسان را می‌دهد. این فناوری در ترجمه ماشینی، چت‌بات‌ها و 
    تحلیل احساسات کاربرد دارد.
    """
    
    # ذخیره متن کتاب در فایل
    book_file = "my_book.txt"
    #with open(book_file, "w", encoding="utf-8") as f:
    #    f.write(book_text)
    #print(f"\n✓ فایل کتاب {book_file} ایجاد شد")
    
    # ============================================
    # بارگذاری و پردازش کتاب
    # ============================================
    
    try:
        # بارگذاری اسناد
        print("\n📚 بارگذاری کتاب...")
        documents = rag.load_documents([book_file])
        
        # تقسیم اسناد به قطعات کوچکتر
        # برای کتاب‌های بزرگ، می‌توانید chunk_size را افزایش دهید
        print("\n✂️  تقسیم کتاب به قطعات...")
        splits = rag.split_documents(documents, chunk_size=500, chunk_overlap=100)
        
        # ایجاد vector store (ذخیره برای استفاده بعدی)
        print("\n🔍 ایجاد پایگاه داده از کتاب...")
        rag.create_vectorstore(splits, persist_directory="./book_db")
        
        # تنظیم زنجیره پرسش و پاسخ
        print("\n⚙️  تنظیم سیستم پرسش و پاسخ...")
        rag.setup_qa_chain()
    except ValueError as e:
        # خطاهای مربوط به API key یا quota
        print(f"\n✗ {e}")
        print("\n" + "="*60)
        print("نکته: برای استفاده از این برنامه نیاز به OpenAI API key با quota است.")
        print("="*60)
        return
    except Exception as e:
        print(f"\n✗ خطای غیرمنتظره: {e}")
        traceback.print_exc()
        return
    
    # ============================================
    # پرسیدن سوالات از کتاب
    # ============================================
    print("\n" + "=" * 60)
    print("پرسش و پاسخ از کتاب:")
    print("=" * 60)
    
    questions = [
        "هوش مصنوعی چیست؟",
        "شبکه‌های عصبی چگونه کار می‌کنند؟",
        "پردازش زبان طبیعی چه کاربردی دارد؟",
        "یادگیری ماشین چیست؟"
    ]
    
    for question in questions:
        print(f"\n❓ سوال: {question}")
        try:
            result = rag.query(question)
            print(f"💡 پاسخ: {result['answer']}")
            print(f"📄 تعداد اسناد منبع: {len(result['source_documents'])}")
        except ValueError as e:
            print(f"✗ {e}")
            break
        except Exception as e:
            print(f"✗ خطا: {e}")
            break
        print("-" * 60)
    
    # ============================================
    # استفاده تعاملی (اختیاری)
    # ============================================
    print("\n" + "=" * 60)
    print("حالت تعاملی:")
    print("برای خروج 'exit' یا 'quit' را تایپ کنید")
    print("=" * 60)
    
    while True:
        question = input("\n❓ سوال خود را بپرسید: ").strip()
        
        if question.lower() in ['exit', 'quit', 'خروج']:
            print("خداحافظ! 👋")
            break
        
        if not question:
            continue
        
        try:
            result = rag.query(question)
            print(f"\n💡 پاسخ: {result['answer']}")
        except ValueError as e:
            # خطاهای مربوط به API key یا quota
            print(f"\n✗ {e}")
        except Exception as e:
            print(f"\n✗ خطا: {e}")
            print("\nTraceback:")
            traceback.print_exc()
    
    # تمیز کردن فایل نمونه (اختیاری)
    # if os.path.exists(book_file):
    #     os.remove(book_file)
    #     print(f"\n✓ فایل {book_file} حذف شد")


if __name__ == "__main__":
    main()

