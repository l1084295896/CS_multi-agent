"""Agent 单元测试 — IntentRouter / KnowledgeRAG / TicketHandler / ComplianceChecker"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agents.intent_router import IntentRouterAgent, IntentCategory, IntentResult
from agents.knowledge_rag import KnowledgeRAGAgent
from agents.ticket_handler import TicketHandlerAgent, TicketStore
from agents.compliance_checker import ComplianceCheckerAgent, ComplianceResult


class TestIntentRouterAgent:
    @pytest.mark.asyncio
    async def test_classify_consultation(self, mock_llm, intent_router_json):
        mock_llm.ainvoke.return_value = AIMessage(content=intent_router_json)
        agent = IntentRouterAgent(mock_llm)

        result = await agent.classify("理财产品A的收益率是多少？")

        assert isinstance(result, IntentResult)
        assert result.primary_intent == IntentCategory.CONSULTATION
        assert result.secondary_intent == "product_inquiry"
        assert result.confidence == 0.95
        assert result.entities == {"product": "理财产品A"}
        assert result.suggested_agent == "knowledge_rag"

    @pytest.mark.asyncio
    async def test_classify_json_parse_failure(self, mock_llm):
        mock_llm.ainvoke.return_value = AIMessage(content="not valid json")
        agent = IntentRouterAgent(mock_llm)

        result = await agent.classify("测试消息")

        assert result.primary_intent == IntentCategory.UNKNOWN
        assert result.confidence == 0.0
        assert result.suggested_agent == "knowledge_rag"

    @pytest.mark.asyncio
    async def test_process_updates_state(self, mock_llm, intent_router_json):
        mock_llm.ainvoke.return_value = AIMessage(content=intent_router_json)
        agent = IntentRouterAgent(mock_llm)

        state = {"messages": [HumanMessage(content="理财产品A收益率？")]}
        result = await agent.process(state)

        assert result["intent"] == "knowledge_rag"
        sub = result["sub_results"]["intent_router"]
        assert sub["primary"] == "consultation"
        assert sub["confidence"] == 0.95

    @pytest.mark.asyncio
    async def test_process_empty_messages(self, mock_llm):
        agent = IntentRouterAgent(mock_llm)
        state = {"messages": []}
        result = await agent.process(state)
        assert result == state

    @pytest.mark.asyncio
    async def test_confidence_flows_to_sub_results(self, mock_llm):
        """验证置信度正确写入 sub_results.intent_router.confidence"""
        mock_llm.ainvoke.return_value = AIMessage(content=json.dumps({
            "primary_intent": "transaction",
            "secondary_intent": "refund_request",
            "confidence": 0.72,
            "entities": {"order_id": "ORD-001"},
            "suggested_agent": "ticket_handler",
        }))
        agent = IntentRouterAgent(mock_llm)
        state = {"messages": [HumanMessage(content="我要退款")]}
        result = await agent.process(state)

        intent_info = result["sub_results"]["intent_router"]
        assert intent_info["confidence"] == 0.72
        assert intent_info["primary"] == "transaction"

    @pytest.mark.asyncio
    async def test_confidence_zero_on_parse_failure(self, mock_llm):
        """JSON 解析失败时置信度应降级为 0.0"""
        mock_llm.ainvoke.return_value = AIMessage(content="invalid json {{{")
        agent = IntentRouterAgent(mock_llm)
        state = {"messages": [HumanMessage(content="测试")]}
        result = await agent.process(state)

        intent_info = result["sub_results"]["intent_router"]
        assert intent_info["confidence"] == 0.0
        assert intent_info["primary"] == "unknown"

    @pytest.mark.asyncio
    async def test_confidence_missing_key_defaults_zero(self, mock_llm):
        """LLM 返回 JSON 缺少 confidence 字段时默认 0.0"""
        mock_llm.ainvoke.return_value = AIMessage(content=json.dumps({
            "primary_intent": "consultation",
            "secondary_intent": "faq",
            "entities": {},
            "suggested_agent": "knowledge_rag",
        }))
        agent = IntentRouterAgent(mock_llm)
        result = await agent.classify("测试")
        assert result.confidence == 0.0


class TestKnowledgeRAGAgent:
    @pytest.mark.asyncio
    async def test_rewrite_query(self, mock_llm):
        mock_llm.ainvoke.return_value = AIMessage(content="理财产品A 年化收益率")
        agent = KnowledgeRAGAgent(mock_llm)

        result = await agent.rewrite_query("那个理财产品A一年能赚多少？")
        assert result == "理财产品A 年化收益率"

    @pytest.mark.asyncio
    async def test_rerank_documents(self, mock_llm, knowledge_rag_rerank_response):
        mock_llm.ainvoke.return_value = knowledge_rag_rerank_response
        agent = KnowledgeRAGAgent(mock_llm)

        docs = [
            {"content": "不相关文档", "source": "a.md"},
            {"content": "理财产品A收益率为3.5%-5.2%", "source": "b.md"},
            {"content": "退款政策说明", "source": "c.md"},
        ]
        result = await agent.rerank_documents("收益率", docs, top_k=2)
        assert len(result) == 2
        assert result[0]["source"] == "a.md"

    @pytest.mark.asyncio
    async def test_rerank_empty_docs(self, mock_llm):
        agent = KnowledgeRAGAgent(mock_llm)
        result = await agent.rerank_documents("query", [])
        assert result == []

    @pytest.mark.asyncio
    async def test_generate_answer_with_context(self, mock_llm):
        mock_llm.ainvoke.return_value = AIMessage(content="理财产品A年化收益率为3.5%-5.2%。来源：faq.md")
        agent = KnowledgeRAGAgent(mock_llm)

        docs = [{"content": "年化收益率3.5%-5.2%", "source": "faq.md"}]
        result = await agent.generate_answer("收益率？", docs)
        assert "3.5%" in result

    @pytest.mark.asyncio
    async def test_generate_answer_no_context(self, mock_llm):
        agent = KnowledgeRAGAgent(mock_llm)
        result = await agent.generate_answer("查询", [])
        assert "抱歉" in result or "未找到" in result


class TestTicketHandlerAgent:
    @pytest.mark.asyncio
    async def test_analyze_and_create_ticket(self, mock_llm, ticket_agent_json):
        mock_llm.ainvoke.return_value = AIMessage(content=ticket_agent_json)
        agent = TicketHandlerAgent(mock_llm)

        info = await agent.analyze_request("我要退款，订单号 ORD-001")
        assert info["action"] == "create"
        assert info["ticket_type"] == "refund"

        result = await agent.create_ticket(info, "user_001")
        assert "TK-" in result
        assert "退款" in result

    @pytest.mark.asyncio
    async def test_query_nonexistent_ticket(self, mock_llm):
        agent = TicketHandlerAgent(mock_llm)
        result = await agent.query_ticket("TK-NONEXIST")
        assert "未找到" in result

    @pytest.mark.asyncio
    async def test_process_creates_ticket(self, mock_llm, ticket_agent_json):
        mock_llm.ainvoke.return_value = AIMessage(content=ticket_agent_json)
        agent = TicketHandlerAgent(mock_llm)

        state = {"messages": [HumanMessage(content="我要退款")], "user_id": "u1"}
        result = await agent.process(state)

        sub = result["sub_results"]["ticket_handler"]
        assert "TK-" in sub

    @pytest.mark.asyncio
    async def test_analyze_json_parse_failure(self, mock_llm):
        mock_llm.ainvoke.return_value = AIMessage(content="not json")
        agent = TicketHandlerAgent(mock_llm)
        info = await agent.analyze_request("测试")
        assert info["action"] == "create"
        assert info["ticket_type"] == "general"


class TestTicketStore:
    def test_create_and_query(self):
        store = TicketStore()
        ticket = store.create("refund", "high", "退款", "明细", "u1")
        assert ticket["ticket_id"].startswith("TK-")

        found = store.query(ticket["ticket_id"])
        assert found["type"] == "refund"

    def test_query_by_user(self):
        store = TicketStore()
        store.create("refund", "high", "t1", "d1", "u1")
        store.create("general", "low", "t2", "d2", "u1")
        store.create("refund", "high", "t3", "d3", "u2")

        u1_tickets = store.query_by_user("u1")
        assert len(u1_tickets) == 2

    def test_update_status(self):
        store = TicketStore()
        ticket = store.create("refund", "high", "t1", "d1", "u1")
        updated = store.update_status(ticket["ticket_id"], "resolved")
        assert updated["status"] == "resolved"


class TestComplianceCheckerAgent:
    @pytest.mark.asyncio
    async def test_rule_check_passes_clean_content(self, mock_llm):
        agent = ComplianceCheckerAgent(mock_llm)
        result = await agent.rule_check("理财产品年化收益率为3.5%-5.2%，投资需谨慎。")
        assert result.passed is True
        assert result.risk_level == "low"

    @pytest.mark.asyncio
    async def test_rule_check_detects_forbidden_terms(self, mock_llm):
        agent = ComplianceCheckerAgent(mock_llm)
        result = await agent.rule_check("这个产品保证收益，稳赚不赔！")
        assert result.passed is False
        assert result.risk_level in ("high", "critical")
        assert len(result.violations) >= 2

    @pytest.mark.asyncio
    async def test_rule_check_detects_pii(self, mock_llm):
        agent = ComplianceCheckerAgent(mock_llm)
        result = await agent.rule_check("我的手机号是13812345678")
        assert result.passed is False
        assert any("PII" in v for v in result.violations)

    @pytest.mark.asyncio
    async def test_mask_pii(self, mock_llm):
        agent = ComplianceCheckerAgent(mock_llm)
        masked = agent._mask_pii("手机13812345678，邮箱test@example.com")
        assert "13812345678" not in masked
        assert "test@example.com" not in masked

    @pytest.mark.asyncio
    async def test_full_check_skips_llm_when_high_risk(self, mock_llm):
        agent = ComplianceCheckerAgent(mock_llm)
        result = await agent.full_check("保证收益零风险稳赚不赔")
        assert result.passed is False
        mock_llm.ainvoke.assert_not_called()

    @pytest.mark.asyncio
    async def test_full_check_calls_llm_when_rule_passes(self, mock_llm, compliance_llm_json):
        mock_llm.ainvoke.return_value = AIMessage(content=compliance_llm_json)
        agent = ComplianceCheckerAgent(mock_llm)
        result = await agent.full_check("正常的产品介绍内容")
        assert result.passed is True
        mock_llm.ainvoke.assert_called_once()

    @pytest.mark.asyncio
    async def test_llm_check_json_parse_failure(self, mock_llm):
        mock_llm.ainvoke.return_value = AIMessage(content="bad json")
        agent = ComplianceCheckerAgent(mock_llm)
        result = await agent.llm_check("内容")
        assert result.passed is True
        assert result.risk_level == "low"
