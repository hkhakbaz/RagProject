# راهنمای نصب و استفاده از Windows Terminal

## چرا Windows Terminal؟

Windows Terminal بهترین گزینه برای نمایش صحیح فارسی است چون:
- ✅ پشتیبانی کامل از UTF-8
- ✅ پشتیبانی از RTL (راست به چپ)
- ✅ فونت‌های بهتر
- ✅ رابط کاربری مدرن

## روش 1: نصب از Microsoft Store (توصیه می‌شود)

1. Microsoft Store را باز کنید
2. در جستجو بنویسید: **Windows Terminal**
3. روی **Install** کلیک کنید
4. بعد از نصب، Windows Terminal را باز کنید

## روش 2: نصب از GitHub

1. به این آدرس بروید: https://github.com/microsoft/terminal/releases
2. آخرین نسخه را دانلود کنید
3. فایل `.msixbundle` را نصب کنید

## استفاده از Windows Terminal

بعد از نصب:

1. Windows Terminal را باز کنید (از منوی Start)
2. به پوشه پروژه بروید:
   ```bash
   cd C:\Users\pc\Desktop\Rag
   ```
3. برنامه را اجرا کنید:
   ```bash
   python example_book.py
   ```

## استفاده از PowerShell (بدون نصب)

اگر نمی‌خواهید Windows Terminal را نصب کنید:

1. فایل `open_powershell.bat` را دوبار کلیک کنید
2. یا از PowerShell استفاده کنید:
   ```powershell
   cd C:\Users\pc\Desktop\Rag
   python example_book.py
   ```

## تنظیم فونت در PowerShell

اگر هنوز مشکل دارید:

1. روی عنوان PowerShell راست کلیک کنید
2. **Properties** > **Font**
3. فونت را به **Consolas** یا **Courier New** تغییر دهید





