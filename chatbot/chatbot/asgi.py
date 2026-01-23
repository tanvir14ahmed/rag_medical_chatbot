"""
ASGI config for chatbot project.
"""

import os
from django.core.asgi import get_asgi_application

import utils.transport
import utils.session
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "chatbot.settings")

application = get_asgi_application()
