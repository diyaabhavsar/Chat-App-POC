from flask import Flask, request, jsonify, send_from_directory
from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()

app = Flask(__name__, static_url_path='/static')

groq_api_key = os.getenv("GROQ_API_KEY")

chat_model = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama3-8b-8192"
)

conversation_history = []
previous_topic = ""

@app.route("/")
def serve_index():
    return send_from_directory(".", "index.html")

@app.post("/chat")
def chat():
    global previous_topic, conversation_history
    data = request.json
    topic = data.get("topic", "").strip()
    message = data.get("message", "").strip()

    if not topic:
        return jsonify({"reply": "Please select a topic first from the dropdown before chatting 😊"})

    if previous_topic and previous_topic != topic:
        conversation_history = []
        previous_topic = topic
        return jsonify({"reply": f"Sure! Switching to the topic: {topic} ✅"})

    previous_topic = topic

    conversation_history.append(HumanMessage(message))

    messages = [
        SystemMessage(f"Stay strictly on topic: {topic}. Be clear, friendly and helpful."),
        *conversation_history
    ]

    response = chat_model(messages)
    reply = response.content
    conversation_history.append(AIMessage(reply))

    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
