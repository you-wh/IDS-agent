import uuid

from utils import Message


class Session:
    def __init__(self, system_messages: list[Message] = None, messages: list[Message] = None):
        self.system_messages = []
        self.messages = []

        if system_messages is not None and isinstance(system_messages, list):
            self.system_messages = system_messages
        if messages is not None and isinstance(messages, list):
            self.messages = messages

    def clear_history(self):
        self.messages.clear()

    def add_message(self, message: Message):
        if self.messages is None:
            self.messages = []
        self.messages.append(message)

    def add_system_message(self, message: Message):
        if self.system_messages is None:
            self.system_messages = []
        self.system_messages.append(message)

    def get_prompts(self):
        return self.system_messages + self.messages

    def get_message(self):
        return self.messages

    def get_system_messages(self):
        return self.system_messages


class SessionManager:
    def __init__(self):
        self.sessions: dict[str, Session] = {}

    def register_session(self, session_id: str = None, system_messages: list[Message] = None,
                         messages: list[Message] = None) -> str:
        if session_id is None:
            session_id = str(uuid.uuid4())
        self.sessions[session_id] = Session(system_messages, messages)
        return session_id

    def get_session(self, session_id: str) -> Session | None:
        if session_id not in self.sessions:
            return None
        return self.sessions[session_id]

    def add_message(self, session_id: str, message: Message) -> Session | None:
        if session_id not in self.sessions:
            return None
        self.sessions[session_id].add_message(message)
        return self.sessions[session_id]

    def add_system_message(self, session_id: str, message: Message) -> Session | None:
        if session_id not in self.sessions:
            return None
        self.sessions[session_id].add_system_message(message)
        return self.sessions[session_id]

    def get_prompts(self, session_id: str) -> list[Message] | None:
        if session_id not in self.sessions:
            return None
        return self.sessions[session_id].get_prompts()
