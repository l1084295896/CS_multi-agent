"""记忆层测试 — ShortTermMemory / LongTermMemory"""

from __future__ import annotations

import pytest


class TestShortTermMemory:
    @pytest.mark.asyncio
    async def test_add_and_get_fallback(self, short_term_memory):
        await short_term_memory.add_message("s1", "user", "你好")
        await short_term_memory.add_message("s1", "assistant", "你好，有什么可以帮助你？")
        history = await short_term_memory.get_history("s1")
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

    @pytest.mark.asyncio
    async def test_get_history_last_n(self, short_term_memory):
        for i in range(10):
            await short_term_memory.add_message("s1", "user", f"msg{i}")
        history = await short_term_memory.get_history("s1", last_n=3)
        assert len(history) == 3

    @pytest.mark.asyncio
    async def test_clear(self, short_term_memory):
        await short_term_memory.add_message("s1", "user", "test")
        await short_term_memory.clear("s1")
        history = await short_term_memory.get_history("s1")
        assert history == []

    @pytest.mark.asyncio
    async def test_context_window_truncation(self, short_term_memory):
        for i in range(5):
            await short_term_memory.add_message("s1", "user", f"短消息{i}")
        window = await short_term_memory.get_context_window("s1", max_tokens=30)
        assert len(window) > 0


class TestLongTermMemory:
    @pytest.mark.asyncio
    async def test_add_and_search(self, long_term_memory):
        doc_id = await long_term_memory.add_document("理财产品A年化收益率3.5%-5.2%", source="faq.md")
        assert len(doc_id) == 12
        assert len(long_term_memory._documents) == 1

    @pytest.mark.asyncio
    async def test_search_finds_document(self, long_term_memory):
        await long_term_memory.add_document("理财产品A年化收益率3.5%-5.2%", source="faq.md")
        await long_term_memory.add_document("退款政策7天内可申请", source="refund.md")
        results = await long_term_memory.search("收益率")
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_search_no_results(self, long_term_memory):
        results = await long_term_memory.search("不存在的关键词")
        assert results == []

    @pytest.mark.asyncio
    async def test_batch_add(self, long_term_memory):
        docs = [
            {"content": "文档1", "source": "a.md"},
            {"content": "文档2", "source": "b.md"},
        ]
        ids = await long_term_memory.add_documents_batch(docs)
        assert len(ids) == 2
        assert len(long_term_memory._documents) == 2

    @pytest.mark.asyncio
    async def test_fallback_search_no_faiss(self, long_term_memory):
        long_term_memory._index = None
        await long_term_memory.add_document("理财产品年化收益率", source="faq.md")
        results = await long_term_memory.search("收益率")
        assert len(results) == 1

    def test_chunk_text(self, long_term_memory):
        text = "段落一的内容。\n\n段落二的内容。\n\n段落三的内容。"
        chunks = long_term_memory._chunk_text(text, chunk_size=10, overlap=3)
        assert len(chunks) > 0
