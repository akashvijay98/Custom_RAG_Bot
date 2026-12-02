"""Chat, retrieval, and backend health routes."""
from flask import Blueprint, request, jsonify, render_template

chat = Blueprint("chat", __name__)

@chat.get('/')
def chat_ui():
    return render_template('chat.html')

@chat.route('/health', methods=['GET'])
def health():
    try:
        from rag_bot.rag.pipeline import backend_status

        backend = backend_status()
        status = "ok" if backend["collection_exists"] else "degraded"
        return jsonify({"status": status, "service": "Flask API", "backend": backend}), 200 if status == "ok" else 503
    except Exception as exc:
        return jsonify({"status": "unavailable", "service": "Flask API", "error": str(exc)}), 503


# API route for similarity search
@chat.route('/similarity_search_query', methods=['POST'])
def query():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "A JSON object is required"}), 400
    query_text = data.get("query", "")

    if not isinstance(query_text, str) or not query_text.strip():
        return jsonify({"error": "Query is required"}), 400
    query_text = query_text.strip()

    try:
        from rag_bot.rag.pipeline import semantic_similarity_search
        results = semantic_similarity_search(query_text)
        response_data = []
        for doc in results:
            response_data.append({
                "content": doc.page_content,  # Extract text content
                "metadata": doc.metadata  # Extract metadata
            })

        return jsonify({"response": response_data})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# API route for Agentic RAG Search
@chat.route('/generate', methods=['POST'])
def generate():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "A JSON object is required"}), 400
        query_text = data.get("query", "")
        if not isinstance(query_text, str) or not query_text.strip():
            return jsonify({"error": "Prompt is required"}), 400
        query_text = query_text.strip()

        # CALL THE AGENT
        # The agent will perform multi-step reasoning internally
        from rag_bot.rag.pipeline import agentic_response
        answer = agentic_response(query_text)

        return jsonify({"response": answer})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
