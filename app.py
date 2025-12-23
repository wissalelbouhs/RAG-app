# app.py
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from pdf_indexer import index_pdf
from rag_pipeline import rag_answer
import os

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__, template_folder="templates")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_pdf():
    file = request.files["file"]
    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    index_pdf(path)

    return jsonify({"status": "PDF indexed successfully"})

@app.route("/chat", methods=["POST"])
def chat():
    question = request.json["prompt"]
    answer = rag_answer(question)
    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(port=5000)
