import gradio as gr
from src.rag_pipeline import generate_answer

def ask_question(query):
    if not query.strip():
        return "Please enter a question.", ""
    try:
        answer, chunks, sources = generate_answer(query)
        source_text = ""
        for i, (chunk, meta) in enumerate(zip(chunks, sources)):
            source_text += f"Source {i+1} - {meta.get('product', 'Unknown')}:\n{chunk[:200]}...\n\n"
        return answer, source_text
    except Exception as e:
        return f"Error: {str(e)}", ""

with gr.Blocks(title="CrediTrust Complaint Analyzer") as app:
    gr.Markdown("# CrediTrust Complaint Analysis Chatbot")
    gr.Markdown("Ask questions about customer complaints across products.")
    
    query = gr.Textbox(label="Your Question", placeholder="e.g. What problems do credit card users report?")
    submit = gr.Button("Ask")
    clear = gr.Button("Clear")
    
    answer = gr.Textbox(label="Answer", lines=5)
    sources = gr.Textbox(label="Sources", lines=10)
    
    submit.click(ask_question, inputs=query, outputs=[answer, sources])
    clear.click(lambda: ("", ""), outputs=[answer, sources])

if __name__ == "__main__":
    app.launch()
