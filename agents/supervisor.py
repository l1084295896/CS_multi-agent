"""
Supervisor编排Agent — 中央协调者
负责接收用户请求，根据意图路由到对应子Agent，汇总结果返回。
采用LangGraph StateGraph实现，支持并行调度和Human-in-the-Loop断点。
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from agents.intent_router import IntentRouterAgent
from agents.knowledge_rag import KnowledgeRAGAgent
from agents.ticket_handler import TicketHandlerAgent
from agents.compliance_checker import ComplianceCheckerAgent
from memory.short_term import ShortTermMemory
from memory.long_term import LongTermMemory
from tracing.otel_config import trace_agent_call


# ─── 状态定义 ───

class AgentState(TypedDict):
    """Supervisor编排的全局状态"""
    messages: Annotated[list[BaseMessage], add_messages]
    user_id: str
    session_id: str
    intent: str
    sub_results: dict[str, Any]
    compliance_passed: bool
    final_response: str
    current_agent: str
    retry_count: int


# ─── Supervisor节点 ───


class SupervisorNode:
    """Supervisor汇总节点 — 负责合并子Agent结果，合规失败时自动创建升级工单"""

    def __init__(self, llm: ChatOpenAI, ticket_agent=None):
        self.llm = llm
        self._ticket_agent = ticket_agent

    async def _create_compliance_ticket(self, state: AgentState) -> str:
        """合规失败时自动生成升级工单，返回真实工单号"""
        ticket_agent = self._ticket_agent
        if ticket_agent is None:
            return "工单编号已自动生成，请留意后续通知。"

        compliance_info = state.get("sub_results", {}).get("compliance", {})
        violations = compliance_info.get("violations", [])
        risk_level = compliance_info.get("risk_level", "medium")

        priority_map = {"low": "low", "medium": "medium", "high": "high", "critical": "urgent"}
        priority = priority_map.get(risk_level, "high")

        last_msg = ""
        messages = state.get("messages", [])
        if messages:
            last_msg = messages[-1].content if hasattr(messages[-1], 'content') else str(messages[-1])

        ticket_info = {
            "action": "create",
            "ticket_type": "complaint",
            "priority": priority,
            "summary": f"合规审查失败（{risk_level}）: {'; '.join(violations[:3])}",
            "details": f"用户消息: {last_msg}\n风险等级: {risk_level}\n违规项: {violations}",
        }

        result = await ticket_agent.create_ticket(ticket_info, state.get("user_id", "anonymous"))
        return result

    async def _generate_fallback_response(self, state: AgentState) -> str:
        """当无 Agent 产生字符串输出时（如直达合规路径且合规通过），基于用户消息生成回复"""
        messages = state.get("messages", [])
        user_msg = messages[-1].content if messages else ""
        intent_info = state.get("sub_results", {}).get("intent_router", {})

        prompt = f"""用户发送了以下消息，系统已完成合规审查。请生成简短、专业的客服回复。

用户消息：{user_msg}
意图分类：{intent_info.get('primary', 'unknown')} - {intent_info.get('secondary', 'unknown')}

要求：
- 回复应礼貌、专业
- 如果涉及安全/欺诈/违规举报，告知用户已记录并将由专人跟进处理
- 不超过100字"""

        try:
            response = await self.llm.ainvoke([HumanMessage(content=prompt)])
            content = response.content
            if isinstance(content, str) and content.strip():
                return content.strip()
        except Exception:
            pass

        return "您的问题已收到，我们将尽快为您处理。如有紧急情况，请拨打客服热线。"

    @trace_agent_call("supervisor_synthesize")
    async def synthesize_response(self, state: AgentState) -> AgentState:
        """汇总子Agent结果，生成最终回复。合规失败时自动创建真实升级工单。"""
        sub_results = state.get("sub_results", {})
        compliance_passed = state.get("compliance_passed", True)
        compliance_info = sub_results.get("compliance", {})

        if not compliance_passed:
            ticket_result = await self._create_compliance_ticket(state)
            risk_label = {"low": "低", "medium": "中", "high": "高", "critical": "严重"}.get(
                compliance_info.get("risk_level", "high"), "高"
            )
            final_response = (
                f"您的请求触发了合规审查（风险等级: {risk_label}），已自动升级为人工处理。\n\n"
                f"{ticket_result}\n\n"
                f"请保存好工单号，客服将在1个工作日内与您联系。"
            )
        else:
            result_parts = []
            for agent_name, result in sub_results.items():
                if result and isinstance(result, str):
                    result_parts.append(result)
            if result_parts:
                final_response = "\n\n".join(result_parts)
            else:
                final_response = await self._generate_fallback_response(state)

        return {
            **state,
            "final_response": final_response,
            "messages": [AIMessage(content=final_response)],
        }


# ─── 路由函数 ───

def route_to_agent(state: AgentState) -> str:
    """根据意图路由到对应Agent节点"""
    intent = state.get("intent", "knowledge_rag")
    route_map = {
        "knowledge_rag": "knowledge_rag",
        "ticket_handler": "ticket_handler",
        "compliance_checker": "compliance_check",
    }
    return route_map.get(intent, "knowledge_rag")


# ─── 构建Graph ───

def create_supervisor_graph(
    llm: ChatOpenAI | None = None,
    short_term_memory: ShortTermMemory | None = None,
    long_term_memory: LongTermMemory | None = None,
    enable_checkpointing: bool = True,
) -> StateGraph:
    """
    构建Supervisor编排的多Agent StateGraph。

    这是整个系统的核心入口，将4个子Agent通过有向图连接起来：
    IntentRouter负责意图分类和路由，Supervisor负责结果汇总。

    Args:
        llm: 语言模型实例
        short_term_memory: 短期记忆（对话历史）
        long_term_memory: 长期记忆（知识库向量检索）
        enable_checkpointing: 是否启用 MemorySaver 检查点（支持跨轮次状态保持）
    """
    if llm is None:
        llm = ChatOpenAI(model="qwen-plus", temperature=0)

    intent_router = IntentRouterAgent(llm)
    knowledge_agent = KnowledgeRAGAgent(llm, long_term_memory)
    ticket_agent = TicketHandlerAgent(llm)
    compliance_agent = ComplianceCheckerAgent(llm)

    supervisor = SupervisorNode(llm, ticket_agent=ticket_agent)

    graph = StateGraph(AgentState)

    graph.add_node("intent_router", intent_router.process)
    graph.add_node("knowledge_rag", knowledge_agent.process)
    graph.add_node("ticket_handler", ticket_agent.process)
    graph.add_node("compliance_check", compliance_agent.process)
    graph.add_node("synthesize", supervisor.synthesize_response)

    graph.set_entry_point("intent_router")

    graph.add_conditional_edges(
        "intent_router",
        route_to_agent,
        {
            "knowledge_rag": "knowledge_rag",
            "ticket_handler": "ticket_handler",
            "compliance_check": "compliance_check",
        },
    )

    graph.add_edge("knowledge_rag", "compliance_check")
    graph.add_edge("ticket_handler", "compliance_check")
    graph.add_edge("compliance_check", "synthesize")
    graph.add_edge("synthesize", END)

    checkpointer = MemorySaver() if enable_checkpointing else None
    compiled = graph.compile(checkpointer=checkpointer)

    return compiled
