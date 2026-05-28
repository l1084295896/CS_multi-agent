"""
FastAPI入口 — 提供REST API + SSE流式响应
"""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import httpx
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain_openai import ChatOpenAI

from agents.supervisor import create_supervisor_graph
from memory.short_term import ShortTermMemory
from memory.long_term import LongTermMemory
from tracing.otel_config import init_tracer, AgentMetrics, set_agent_metrics

load_dotenv()


class DashScopeEmbeddings:
    """DashScope 文本嵌入（原生 API，兼容 OpenAIEmbeddings 接口）"""

    def __init__(self, model: str, api_key: str):
        self.model = model
        self._api_key = api_key
        self._url = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(30.0))
        return self._client

    async def embed_query(self, text: str) -> list[float]:
        embeddings = await self.embed_documents([text])
        return embeddings[0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        payload = {
            "model": self.model,
            "input": {"texts": texts},
            "parameters": {"text_type": "query"},
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        client = self._get_client()
        response = await client.post(self._url, json=payload, headers=headers)

        if response.status_code != 200:
            raise RuntimeError(
                f"DashScope embedding API 返回错误状态码 {response.status_code}: "
                f"{response.text[:500]}"
            )

        data = response.json()
        embeddings = data.get("output", {}).get("embeddings", [])
        return [e["embedding"] for e in embeddings]


_llm_base_url = os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
_llm_api_key = os.getenv("DASHSCOPE_API_KEY", "sk-placeholder")
_llm_model = os.getenv("LLM_MODEL_NAME", "qwen-plus")

llm = ChatOpenAI(
    model=_llm_model,
    api_key=_llm_api_key,
    base_url=_llm_base_url,
    temperature=0,
)

_embedding_model = DashScopeEmbeddings(
    model=os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-v3"),
    api_key=_llm_api_key,
)
_embedding_dim = int(os.getenv("EMBEDDING_DIM", "1024"))

short_term_memory = ShortTermMemory(redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"))
long_term_memory = LongTermMemory(
    index_path=os.getenv("FAISS_INDEX_PATH", "./vector_store/faiss_index"),
    embedding_dim=_embedding_dim,
    embedding_model=_embedding_model,
)
metrics = AgentMetrics()
set_agent_metrics(metrics)
graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global graph

    init_tracer(
        service_name=os.getenv("OTEL_SERVICE_NAME", "smart-cs-multi-agent"),
        otlp_endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"),
    )

    graph = create_supervisor_graph(
        llm=llm,
        short_term_memory=short_term_memory,
        long_term_memory=long_term_memory,
    )

    if not long_term_memory.index_path.exists():
        await long_term_memory.add_document(
            content="我们的理财产品A年化收益率为3.5%-5.2%，投资期限为6个月至3年，最低投资金额10000元。注意：理财非存款，产品有风险，投资须谨慎。",
            source="product_faq.md",
        )
        await long_term_memory.add_document(
            content="退款政策：用户在购买后7天内可申请无理由退款，超过7天需提供合理原因。退款将在3-5个工作日内原路退回。",
            source="refund_policy.md",
        )
        await long_term_memory.add_document(
            content="开户流程：1.准备身份证原件 2.填写开户申请表 3.进行视频认证 4.设置交易密码 5.完成风险评估问卷。整个流程约需15-30分钟。",
            source="account_guide.md",
        )
        long_term_memory.save()

    yield


app = FastAPI(
    title="智能客服多Agent系统",
    description="基于LangGraph的Supervisor编排多Agent智能客服系统",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    """聊天前端页面"""
    return FileResponse("static/index.html")


class ChatRequest(BaseModel):
    message: str
    user_id: str = "anonymous"
    session_id: str | None = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    intent: str
    confidence: float
    compliance_passed: bool


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """主聊天接口"""
    if graph is None:
        raise HTTPException(status_code=503, detail="系统初始化中")

    msg = request.message.strip()
    if not msg:
        raise HTTPException(status_code=422, detail="消息不能为空")
    if len(msg) < 2:
        return ChatResponse(
            response="您好！请问有什么可以帮助您的？您可以输入具体的问题，例如：\n- 理财产品A的收益率是多少？\n- 我要退款\n- 开户需要什么流程？",
            session_id=request.session_id or str(uuid.uuid4()),
            intent="system",
            confidence=0.0,
            compliance_passed=True,
        )

    session_id = request.session_id or str(uuid.uuid4())

    await short_term_memory.add_message(session_id, "user", request.message)

    from langchain_core.messages import HumanMessage

    initial_state = {
        "messages": [HumanMessage(content=request.message)],
        "user_id": request.user_id,
        "session_id": session_id,
        "intent": "",
        "sub_results": {},
        "compliance_passed": True,
        "final_response": "",
        "current_agent": "",
        "retry_count": 0,
    }

    config = {"configurable": {"thread_id": session_id}}

    try:
        result = await graph.ainvoke(initial_state, config=config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")

    final_response = result.get("final_response", "系统处理异常，请稍后重试")

    # 从 sub_results 中提取置信度
    sub_results = result.get("sub_results", {})
    intent_info = sub_results.get("intent_router", {})
    confidence = intent_info.get("confidence", 0.0) if isinstance(intent_info, dict) else 0.0

    await short_term_memory.add_message(session_id, "assistant", final_response)

    return ChatResponse(
        response=final_response,
        session_id=session_id,
        intent=result.get("intent", "unknown"),
        confidence=confidence,
        compliance_passed=result.get("compliance_passed", True),
    )


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    """获取对话历史"""
    history = await short_term_memory.get_history(session_id)
    return {"session_id": session_id, "messages": history}


@app.get("/api/metrics")
async def get_metrics():
    """获取系统指标"""
    return {
        "agent_metrics": metrics.get_summary(),
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "1.0.0"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=True,
    )
