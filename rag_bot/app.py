"""Application factory and WSGI entry point."""
from flask import Flask
from flask_cors import CORS

from rag_bot.api.chat import chat
from rag_bot.catalog.api import catalog


def create_app(config=None):
    app = Flask(__name__)
    app.config.from_mapping(MAX_CONTENT_LENGTH=25 * 1024 * 1024)
    if config:
        app.config.update(config)
    CORS(app)
    app.register_blueprint(chat)
    app.register_blueprint(catalog)
    return app


app = create_app()
