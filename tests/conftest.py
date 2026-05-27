from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage

from memory.short_term import ShortTermMemory
from memory.long_term import LongTermMemory


@pytest.fixture
def mock_llm():
    """返回一个可编程的 mock ChatOpenAI 实例"""
    llm = MagicMock()
    llm.ainvoke = AsyncMock()
    return llm


@pytest.fixture
def short_term_memory():
    return ShortTermMemory(redis_url="redis://localhost:6379/0")


@pytest.fixture
def long_term_memory(tmp_path):
    return LongTermMemory(index_path=str(tmp_path / "faiss_index"))


@pytest.fixture
def intent_router_json():
    """模拟 IntentRouterAgent 的 LLM 返回"""
    return json.dumps({
        "primary_intent": "consultation",
        "secondary_intent": "product_inquiry",
        "confidence": 0.95,
        "entities": {"product": "理财产品A"},
        "suggested_agent": "knowledge_rag",
    })


@pytest.fixture
def ticket_agent_json():
    """模拟 TicketHandlerAgent 的 LLM 返回"""
    return json.dumps({
        "action": "create",
        "ticket_type": "refund",
        "priority": "high",
        "summary": "退款申请",
        "details": "订单号 ORD-001 申请退款",
    })


@pytest.fixture
def compliance_llm_json():
    """模拟 ComplianceCheckerAgent LLM 审查返回"""
    return json.dumps({
        "passed": True,
        "risk_level": "low",
        "violations": [],
        "suggestions": [],
    })


@pytest.fixture
def knowledge_rag_rerank_response():
    """模拟 KnowledgeRAGAgent 重排序返回"""
    return AIMessage(content="0,2")
