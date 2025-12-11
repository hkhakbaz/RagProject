"""
RAG با رابط کاربری Gradio
یک UI زیبا و ساده برای پرسش و پاسخ از اسناد
"""

import sys
import os

# تنظیم encoding
if sys.platform == 'win32':
    os.system('chcp 65001 >nul 2>&1')

import gradio as gr
import glob
from rag_dual_mode import DualModeRAG, check_database_valid, get_files_fingerprint

# متغیرهای گلوبال
rag_instance = None
current_mode = "simple"


def get_available_files():
    """پیدا کردن فایل‌های موجود"""
    txt_files = glob.glob("*.txt")
    pdf_files = glob.glob("*.pdf")
    md_files = glob.glob("*.md")
    
    files = [f for f in txt_files + pdf_files + md_files 
             if not f.lower().startswith('readme')]
    return files


def initialize_rag(mode):
    """راه‌اندازی RAG"""
    global rag_instance, current_mode
    
    try:
        current_mode = mode
        rag_instance = DualModeRAG(mode=mode)
        
        files = get_available_files()
        db_directory = "./dual_mode_db"
        
        if not files:
            return "⚠️ هیچ فایلی پیدا نشد! لطفاً فایل PDF یا TXT در پوشه قرار دهید.", []
        
        # بررسی کش
        is_valid, reason = check_database_valid(db_directory, files)
        
        if is_valid:
            rag_instance.load_vectorstore(db_directory)
            if mode == "analytical":
                rag_instance.setup_qa_chain()
            return f"✅ دیتابیس از کش بارگذاری شد ({len(files)} فایل)", files
        else:
            # ساخت دیتابیس جدید
            documents = rag_instance.load_documents(files)
            if not documents:
                return "❌ خطا در بارگذاری فایل‌ها", []
            
            # chunk_size کوچکتر برای فایل‌های بزرگ
            splits = rag_instance.split_documents(documents, chunk_size=400, chunk_overlap=50)
            # batch_size=20 برای جلوگیری از خطای token limit
            rag_instance.create_vectorstore(splits, persist_directory=db_directory, source_files=files, batch_size=20)
            
            if mode == "analytical":
                rag_instance.setup_qa_chain()
            
            return f"✅ دیتابیس ساخته شد ({len(files)} فایل، {len(splits)} قطعه)", files
            
    except Exception as e:
        return f"❌ خطا: {str(e)}", []


def ask_question(question, mode, num_results):
    """پرسیدن سوال"""
    global rag_instance, current_mode
    
    print(f"🔍 سوال: {question[:50]}... | حالت: {mode}")
    
    if not question.strip():
        return "لطفاً یک سوال وارد کنید.", ""
    
    try:
        # اگر mode تغییر کرده یا RAG آماده نیست، دوباره initialize کن
        if rag_instance is None or rag_instance.vectorstore is None or current_mode != mode:
            print("🔄 راه‌اندازی مجدد RAG...")
            status, _ = initialize_rag(mode)
            if "❌" in status or "⚠️" in status:
                return status, ""
        
        print("📊 در حال جستجو...")
        result = rag_instance.query(question, num_results=int(num_results))
        print(f"✅ {len(result.get('texts', result.get('source_documents', [])))} نتیجه پیدا شد")
        
        if mode == "simple":
            # حالت ساده
            output = ""
            for i, (text, source) in enumerate(zip(result['texts'], result['sources']), 1):
                output += f"### 📄 نتیجه {i}\n"
                output += f"**منبع:** {source}\n\n"
                output += f"{text[:800]}{'...' if len(text) > 800 else ''}\n\n"
                output += "---\n\n"
            
            sources = "\n".join([f"• {s}" for s in set(result['sources'])])
            return output, sources
        else:
            # حالت تحلیلی
            answer = result['answer']
            sources = "\n".join([f"• {doc.metadata.get('source_file', doc.metadata.get('source', '?'))}" 
                                for doc in result['source_documents'][:5]])
            return answer, sources
            
    except Exception as e:
        return f"❌ خطا: {str(e)}", ""


def refresh_files():
    """بروزرسانی لیست فایل‌ها"""
    files = get_available_files()
    if files:
        file_list = "\n".join([f"{'📕' if f.endswith('.pdf') else '📄'} {f}" for f in files])
        return f"**{len(files)} فایل پیدا شد:**\n\n{file_list}"
    return "⚠️ هیچ فایلی پیدا نشد"


def rebuild_database(mode):
    """بازسازی دیتابیس"""
    global rag_instance
    
    # حذف دیتابیس قبلی
    import shutil
    db_dir = "./dual_mode_db"
    if os.path.exists(db_dir):
        shutil.rmtree(db_dir)
    
    rag_instance = None
    status, files = initialize_rag(mode)
    return status


# ساخت رابط کاربری
with gr.Blocks() as demo:
    
    gr.Markdown("""
    # 🤖 سیستم پرسش و پاسخ هوشمند (RAG)
    
    از اسناد PDF و متنی خود سوال بپرسید و پاسخ دریافت کنید.
    """)
    
    with gr.Row():
        with gr.Column(scale=2):
            # بخش سوال
            question_input = gr.Textbox(
                label="❓ سوال شما",
                placeholder="سوال خود را اینجا بنویسید...",
                lines=2
            )
            
            with gr.Row():
                mode_select = gr.Radio(
                    choices=["simple", "analytical"],
                    value="simple",
                    label="حالت پاسخ‌دهی (simple=رایگان | analytical=OpenAI)"
                )
                num_results = gr.Slider(
                    minimum=1, maximum=10, value=5, step=1,
                    label="تعداد نتایج"
                )
            
            ask_btn = gr.Button("🔍 جستجو", variant="primary")
            
            # پاسخ
            answer_output = gr.Markdown(label="💡 پاسخ")
        
        with gr.Column(scale=1):
            # پنل کناری
            gr.Markdown("### 📁 فایل‌های موجود")
            files_display = gr.Markdown(value=refresh_files())
            
            refresh_btn = gr.Button("🔄 بروزرسانی لیست")
            rebuild_btn = gr.Button("🔨 بازسازی دیتابیس", variant="secondary")
            
            gr.Markdown("### 📚 منابع استفاده شده")
            sources_output = gr.Markdown()
            
            status_output = gr.Markdown("⏳ در انتظار...")
    
    # رویدادها
    ask_btn.click(
        fn=ask_question,
        inputs=[question_input, mode_select, num_results],
        outputs=[answer_output, sources_output]
    )
    
    question_input.submit(
        fn=ask_question,
        inputs=[question_input, mode_select, num_results],
        outputs=[answer_output, sources_output]
    )
    
    refresh_btn.click(
        fn=refresh_files,
        outputs=[files_display]
    )
    
    rebuild_btn.click(
        fn=rebuild_database,
        inputs=[mode_select],
        outputs=[status_output]
    )
    
    # هنگام لود شدن
    def on_load():
        status, _ = initialize_rag("simple")
        print(f"📌 وضعیت اولیه: {status}")
        return status
    
    demo.load(
        fn=on_load,
        outputs=[status_output]
    )


if __name__ == "__main__":
    print("🚀 در حال راه‌اندازی...")
    print("📍 آدرس: http://localhost:7870")
    demo.launch(
        server_name="0.0.0.0",
        server_port=7870,
        share=False,
        inbrowser=True
    )
