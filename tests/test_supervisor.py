"""Supervisor Graph 测试"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from langchain_core.messages import AIMessage, HumanMessage

from agents.supervisor import create_supervisor_graph, route_to_agent, SupervisorNode
from agents.ticket_handler import TicketHandlerAgent
from memory.long_term import LongTermMemory


class TestRouteToAgent:
    def test_routes_knowledge_rag(self):
        state = {"intent": "knowledge_rag"}
        assert route_to_agent(state) == "knowledge_rag"  # type: ignore[arg-type]

    def test_routes_ticket_handler(self):
        state = {"intent": "ticket_handler"}
        assert route_to_agent(state) == "ticket_handler"  # type: ignore[arg-type]

    def test_routes_compliance_checker_to_compliance_check(self):
        state = {"intent": "compliance_checker"}
        assert route_to_agent(state) == "compliance_check"  # type: ignore[arg-type]

    def test_default_to_knowledge_rag_on_unknown(self):
        state = {"intent": "nonexistent"}
        assert route_to_agent(state) == "knowledge_rag"  # type: ignore[arg-type]

    def test_default_to_knowledge_rag_on_missing(self):
        state = {}
        assert route_to_agent(state) == "knowledge_rag"  # type: ignore[arg-type]


class TestSupervisorNode:
    @pytest.mark.asyncio
    async def test_synthesize_merges_string_results(self, mock_llm):
        supervisor = SupervisorNode(mock_llm)

        state = {
            "sub_results": {
                "knowledge_rag": "产品A收益率为3.5%-5.2%",
                "intent_router": {"primary": "consultation"},  # 应被过滤
                "compliance": {"passed": True},                 # 应被过滤
            },
            "compliance_passed": True,
        }
        result = await supervisor.synthesize_response(state)  # type: ignore[arg-type]
        assert "产品A收益率为3.5%-5.2%" in result["final_response"]
        assert result["messages"][0].content == result["final_response"]

    @pytest.mark.asyncio
    async def test_synthesize_compliance_failed(self, mock_llm):
        """无 ticket_agent 时合规失败返回兜底文案"""
        supervisor = SupervisorNode(mock_llm)

        state = {"sub_results": {}, "compliance_passed": False}
        result = await supervisor.synthesize_response(state)  # type: ignore[arg-type]
        assert "升级为人工处理" in result["final_response"]
        assert "工单编号已自动生成" in result["final_response"]

    @pytest.mark.asyncio
    async def test_synthesize_compliance_failed_creates_real_ticket(self, mock_llm):
        """合规失败且有 ticket_agent 时生成真实工单号"""
        ticket_agent = TicketHandlerAgent(mock_llm)
        supervisor = SupervisorNode(mock_llm, ticket_agent=ticket_agent)

        state = {
            "sub_results": {
                "compliance": {
                    "passed": False,
                    "risk_level": "high",
                    "violations": ["包含违规金融用语: '保证收益'"],
                },
            },
            "compliance_passed": False,
            "messages": [],
            "user_id": "test_user",
        }
        result = await supervisor.synthesize_response(state)  # type: ignore[arg-type]
        assert "TK-" in result["final_response"]
        assert "升级为人工处理" in result["final_response"]

    @pytest.mark.asyncio
    async def test_synthesize_no_results(self, mock_llm):
        """无字符串结果、无用户消息时走回退响应（LLM 生成或兜底文案）"""
        mock_llm.ainvoke.return_value = AIMessage(content="您的问题已收到，我们将尽快处理。")
        supervisor = SupervisorNode(mock_llm)

        state = {"sub_results": {}, "compliance_passed": True}
        result = await supervisor.synthesize_response(state)  # type: ignore[arg-type]
        assert "抱歉" not in result["final_response"]

    @pytest.mark.asyncio
    async def test_synthesize_direct_compliance_path(self, mock_llm):
        """直达合规路径且合规通过时，用 LLM 生成有意义的回复"""
        mock_llm.ainvoke.return_value = AIMessage(content="您举报的安全问题已记录，我们的风控团队将在1个工作日内与您联系。")
        supervisor = SupervisorNode(mock_llm)

        state = {
            "sub_results": {
                "intent_router": {"primary": "compliance", "secondary": "fraud_report"},
                "compliance": {"passed": True, "risk_level": "low", "violations": []},
            },
            "compliance_passed": True,
            "messages": [HumanMessage(content="我怀疑有人盗刷了我的银行卡")],
        }
        result = await supervisor.synthesize_response(state)  # type: ignore[arg-type]
        assert "抱歉" not in result["final_response"]
        assert len(result["final_response"]) > 10

    @pytest.mark.asyncio
    async def test_synthesize_fallback_llm_exception(self, mock_llm):
        """LLM 回退响应抛异常时，返回兜底文案"""
        mock_llm.ainvoke.side_effect = Exception("LLM timeout")
        supervisor = SupervisorNode(mock_llm)

        state = {
            "sub_results": {},
            "compliance_passed": True,
            "messages": [HumanMessage(content="测试消息")],
        }
        result = await supervisor.synthesize_response(state)  # type: ignore[arg-type]
        assert "抱歉" not in result["final_response"]
        assert len(result["final_response"]) > 0


class TestGraphConstruction:
    def test_create_graph_structure(self, mock_llm):
        ltm = LongTermMemory()

        graph = create_supervisor_graph(
            llm=mock_llm,
            long_term_memory=ltm,
            enable_checkpointing=False,
        )

        nodes = list(graph.get_graph().nodes.keys())
        assert "intent_router" in nodes
        assert "knowledge_rag" in nodes
        assert "ticket_handler" in nodes
        assert "compliance_check" in nodes
        assert "synthesize" in nodes

    def test_create_graph_without_checkpointing(self, mock_llm):
        graph = create_supervisor_graph(
            llm=mock_llm,
            long_term_memory=LongTermMemory(),
            enable_checkpointing=False,
        )
        assert graph is not None
        nodes = list(graph.get_graph().nodes.keys())
        assert "intent_router" in nodes
        assert "synthesize" in nodes
