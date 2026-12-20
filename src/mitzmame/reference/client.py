"""ReferenceClient：参照MCP を呼び、呼び出しの文脈を必ず付ける（MCP 設計書 5.2）"""

from __future__ import annotations

import json
from contextlib import AsyncExitStack
from typing import Any

from .server import META_KEY, CallContext


class ReferenceClient:
    def __init__(self, server: Any, base_context: CallContext | None = None) -> None:
        """
        Args:
            server: mcp.Client に渡すもの（MCPServer のインスタンス、URL、StdioServerParameters）
            base_context: すべての呼び出しに付ける文脈（run_id、試験用の文書の除外など）
        """
        self._server = server
        self.base = base_context or CallContext()
        self._stack: AsyncExitStack | None = None
        self.client = None

    async def __aenter__(self) -> "ReferenceClient":
        from mcp import Client

        self._stack = AsyncExitStack()
        self.client = await self._stack.enter_async_context(Client(self._server))
        return self

    async def __aexit__(self, *exc) -> None:
        if self._stack is not None:
            await self._stack.aclose()

    def context_for(self, **override) -> CallContext:
        data = self.base.model_dump()
        for k, v in override.items():
            if k in ("exclude_sentence_ids", "exclude_documents"):
                data[k] = list(dict.fromkeys([*data.get(k, []), *v]))  # 足す（基本の除外は外さない）
            else:
                data[k] = v
        return CallContext.model_validate(data)

    async def call(self, tool: str, arguments: dict, **context_override) -> dict:
        """ツールを呼ぶ。文脈は arguments ではなく _meta で渡すので、LLM が書き換えることはできない"""
        assert self.client is not None, "async with ReferenceClient(...) の中で使ってください"
        cc = self.context_for(**context_override)
        r = await self.client.call_tool(tool, arguments, meta={META_KEY: cc.model_dump(mode="json")})
        if getattr(r, "is_error", False):
            raise RuntimeError(f"参照MCP {tool}: " + " ".join(getattr(c, "text", "") for c in r.content))
        sc = getattr(r, "structured_content", None)
        if sc is not None:
            return sc
        return json.loads("".join(getattr(c, "text", "") for c in r.content))
