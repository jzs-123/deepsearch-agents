"""回归测试：知识库可视化文档审阅、多文件自定义命名、改名替换清理旧版、版本号与修改次数递增。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from app.rag.config import RagConfig
from app.rag.pipeline import RagPipeline
from app.rag.vectorstore import list_knowledge_bases


class StubEmbedder:
    """确定性轻量向量 stub，用于单元测试无需加载大模型。"""

    fingerprint = "stub:unit:16"
    dim = 16

    def _vec(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        arr = np.array([b / 255.0 for b in digest[: self.dim]], dtype=np.float32)
        norm = float(np.linalg.norm(arr)) or 1.0
        return arr / norm

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def encode_one(self, text: str, is_query: bool = False) -> np.ndarray:
        return self._vec(text)


def _make_pipeline(tmp_path: Path, kb: str = "demo_kb") -> RagPipeline:
    cfg = RagConfig(
        data_dir=tmp_path / "rag_data",
        embedding_provider="hash",
        rerank_mode="off",
        cache_enabled=False,
        audit_enabled=False,
    )
    return RagPipeline(kb=kb, config=cfg, embedder=StubEmbedder(), create=True)


def test_kb_version_increments_and_renamed_reupload_removes_old_chunks(tmp_path: Path):
    src_dir = tmp_path / "batch1"
    src_dir.mkdir()
    (src_dir / "raw_a.md").write_text("# 冷链规则\n\n冷库温度要求为 2℃ 到 8℃，旧版备注 ALPHA_OLD。", encoding="utf-8")
    (src_dir / "raw_b.md").write_text("# 召回规则\n\n一级召回须在 24 小时内通知。", encoding="utf-8")

    pipe = _make_pipeline(tmp_path, "医药合规")
    r1 = pipe.ingest(
        src_dir,
        file_metadata={
            "raw_a.md": {"document_key": "冷链规范", "display_name": "冷链规范"},
            "raw_b.md": {"document_key": "召回制度", "display_name": "召回制度"},
        },
    )
    assert r1.kb_version == 1
    assert r1.revision_count == 0
    assert r1.doc_count == 2
    assert r1.chunks_replaced == 0

    docs = pipe.list_documents(preview_chunks=2, preview_chars=120)
    assert len(docs) == 2
    by_key = {d["document_key"]: d for d in docs}
    assert by_key["冷链规范"]["display_name"] == "冷链规范"
    assert "ALPHA_OLD" in by_key["冷链规范"]["summary"]
    assert len(by_key["冷链规范"]["previews"]) >= 1

    # 改名重新上传：文件名从 raw_a.md 改为 raw_a_v2.md，但绑定同一个 document_key="冷链规范"
    v2_file = tmp_path / "raw_a_v2.md"
    v2_file.write_text("# 冷链规则（修订）\n\n冷库温度严格控制 2℃ 到 8℃，新版备注 BETA_NEW。", encoding="utf-8")
    r2 = pipe.ingest(
        v2_file,
        file_metadata={
            "raw_a_v2.md": {"document_key": "冷链规范", "display_name": "冷链规范（2026修订）"},
        },
    )
    assert r2.kb_version == 2
    assert r2.revision_count == 1
    assert r2.chunks_replaced >= 1
    assert r2.doc_count == 2

    # 验证旧版 ALPHA_OLD 已从向量库和 BM25 双路彻底清除，新版 BETA_NEW 生效
    all_texts = "\n".join(c.text for c in pipe.store.all_chunks())
    assert "ALPHA_OLD" not in all_texts
    assert "BETA_NEW" in all_texts
    hits_old = pipe.search("ALPHA_OLD", top_n=4)
    assert all("ALPHA_OLD" not in h.chunk.text for h in hits_old)
    hits_new = pipe.search("BETA_NEW", top_n=4)
    assert any("BETA_NEW" in h.chunk.text for h in hits_new)

    # 删除一篇文档，版本升级到 v3（累计修改 2 次）
    deleted = pipe.delete_document_by_key("召回制度")
    assert deleted["chunks_deleted"] >= 1
    assert deleted["kb_version"] == 3
    assert deleted["revision_count"] == 2
    assert deleted["doc_count"] == 1
    assert len(pipe.list_documents()) == 1

    # list_knowledge_bases 磁盘摘要反映最新版本号、修改次数与文档数
    summaries = list_knowledge_bases(tmp_path / "rag_data")
    assert len(summaries) == 1
    assert summaries[0]["kb_version"] == 3
    assert summaries[0]["revision_count"] == 2
    assert summaries[0]["doc_count"] == 1
    assert len(pipe.store.meta["version_history"]) == 3


def test_legacy_kb_without_kb_version_upgrades_cleanly(tmp_path: Path):
    pipe = _make_pipeline(tmp_path, "legacy_kb")
    f1 = tmp_path / "doc1.md"
    f1.write_text("# 文档一\n\n初始正文内容。", encoding="utf-8")
    pipe.ingest(f1)

    # 模拟旧库 meta.json 中没有 kb_version / revision_count / doc_count
    meta_path = tmp_path / "rag_data" / "legacy_kb" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("kb_version", None)
    meta.pop("revision_count", None)
    meta.pop("doc_count", None)
    meta.pop("version_history", None)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    # 读取摘要兼容旧库（默认视为 v1, 修改 0 次, 正确扫出 doc_count=1）
    summaries = list_knowledge_bases(tmp_path / "rag_data")
    assert summaries[0]["kb_version"] == 1
    assert summaries[0]["revision_count"] == 0
    assert summaries[0]["doc_count"] == 1

    # 再次向旧库追加文档时平滑升级到 v2 / 修改 1 次
    pipe2 = _make_pipeline(tmp_path, "legacy_kb")
    f2 = tmp_path / "doc2.md"
    f2.write_text("# 文档二\n\n新增正文内容。", encoding="utf-8")
    r2 = pipe2.ingest(f2)
    assert r2.kb_version == 2
    assert r2.revision_count == 1
    assert r2.doc_count == 2
