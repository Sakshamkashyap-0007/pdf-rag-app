# 📚 PDF RAG App — Gemini LLM + Streamlit

A clean, production-style Retrieval-Augmented Generation (RAG) demo that:

✔ Loads & processes PDFs  
✔ Splits text into chunks  
✔ Creates embeddings  
✔ Stores vectors in ChromaDB  
✔ Retrieves relevant context  
✔ Uses Gemini LLM to answer questions  
✔ Displays retrieved chunks for transparency  

This project demonstrates how to build a practical RAG pipeline from scratch using Python.

---



### 1️⃣ Clone the Repository
```bash
git clone https://github.com/Sakshamkashyap-0007/pdf-rag-app.git
cd pdf-rag-app
🔹 1. Clone the Repository


🔹 2. Create a Virtual Environment
python -m venv .venv

🔹 3. Activate the Environment (Windows)
.\.venv\Scripts\activate


You should now see:

(.venv)

🔹 4. Install Dependencies
pip install -r requirements.txt


🔹 5. Add the Required PDFs

This project is designed to run using ONLY two specific research papers.

Download and place them into the data/ folder using exact filenames:

pdf-rag-app/
 └── data/
      ├── paper1.pdf    (https://arxiv.org/pdf/2506.02153)
      └── paper2.pdf    (Anthropic reasoning models paper)


⚠️ Do NOT rename these files.
The app automatically loads only paper1.pdf and paper2.pdf.

🔹 6. Run the Application
streamlit run src/ui/app.py


Your browser will open:

http://localhost:8501