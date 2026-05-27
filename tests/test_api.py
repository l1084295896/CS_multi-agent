"""API 端点测试"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api_client(monkeypatch):
    """创建 TestClient，mock 掉所有外部依赖"""
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")

    with (
        patch("api.main.init_tracer"),
        patch("api.main.ChatOpenAI", MagicMock()),
        patch("api.main.DashScopeEmbeddings", MagicMock()),
    ):
        from api.main import app

    # replace singletons with mocks after import
    from api import main as api_module
    api_module.working_memory = MagicMock()
    stm = MagicMock()
    stm.get_history = AsyncMock(return_value=[])
    stm.add_message = AsyncMock()
    api_module.short_term_memory = stm
    api_module.long_term_memory = MagicMock()
    api_module.graph = AsyncMock()

    client = TestClient(app)
    yield client


class TestHealthEndpoint:
    def test_health_check(self, api_client):
        response = api_client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "healthy", "version": "1.0.0"}


class TestMetricsEndpoint:
    def test_metrics(self, api_client):
        response = api_client.get("/api/metrics")
        assert response.status_code == 200
        data = response.json()
        assert "agent_metrics" in data


class TestChatEndpoint:
    def test_chat_returns_503_when_not_initialized(self, api_client, monkeypatch):
        from api import main as api_module
        api_module.graph = None  # 模拟未初始化状态
        response = api_client.post("/api/chat", json={
            "user_id": "u1",
            "message": "测试消息",
        })
        assert response.status_code == 503

    def test_chat_request_schema_validation(self, api_client):
        """缺少必填字段 message 时应返回 422"""
        response = api_client.post("/api/chat", json={"user_id": "u1"})
        assert response.status_code == 422


class TestHistoryEndpoint:
    def test_history_returns_session_id(self, api_client):
        response = api_client.get("/api/history/test-session")
        assert response.status_code == 200
        data = response.json()
        assert data["session_id"] == "test-session"
        assert "messages" in data
