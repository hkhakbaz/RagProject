"""
اسکریپت برای رفع مشکل نمایش فارسی در Windows
این فایل را قبل از اجرای برنامه‌های دیگر اجرا کنید
"""

import sys
import os

def fix_farsi_display():
    """تنظیم console برای نمایش صحیح فارسی"""
    if sys.platform == 'win32':
        # تغییر code page به UTF-8
        os.system('chcp 65001')
        
        # تنظیم فونت console به فونتی که فارسی را پشتیبانی می‌کند
        try:
            import ctypes
            from ctypes import wintypes
            
            kernel32 = ctypes.windll.kernel32
            
            # تنظیم code page
            kernel32.SetConsoleOutputCP(65001)
            kernel32.SetConsoleCP(65001)
            
            # تنظیم فونت (اختیاری)
            # می‌توانید فونت‌های مختلف را امتحان کنید
            print("✓ تنظیمات UTF-8 اعمال شد")
            print("💡 اگر هنوز مشکل دارید، فونت Terminal را به 'Consolas' یا 'Courier New' تغییر دهید")
            
        except Exception as e:
            print(f"⚠️  خطا در تنظیمات: {e}")
            print("💡 لطفاً Terminal را به صورت دستی به UTF-8 تنظیم کنید")

if __name__ == "__main__":
    fix_farsi_display()
    print("\n" + "="*60)
    print("برای استفاده:")
    print("1. این فایل را اجرا کنید: python fix_farsi_display.py")
    print("2. سپس برنامه اصلی را اجرا کنید")
    print("="*60)





