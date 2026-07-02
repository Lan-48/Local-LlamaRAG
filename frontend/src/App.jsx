import { useState } from "react";
import { uploadFile, chat } from "./api";
import "./App.css";

export default function App() {
  // ── 状态（React 用 useState 存页面数据，变了就重新渲染）──
  const [question, setQuestion] = useState("");       // 输入框里的问题
  const [answer, setAnswer] = useState("");           // LLM 回答
  const [sources, setSources] = useState([]);       // 来源文件名列表
  const [uploadMsg, setUploadMsg] = useState("");   // 上传结果提示
  const [loading, setLoading] = useState(false);    // 是否正在请求（防重复点击）
  const [error, setError] = useState("");           // 错误信息

  // ── 上传处理 ──
  async function handleUpload(e) {
    const file = e.target.files?.[0]; // 用户选中的第一个文件
    if (!file) return;

    setError("");
    setUploadMsg("");
    setLoading(true);
    try {
      const data = await uploadFile(file);
      setUploadMsg(`✓ ${data.message}：${data.filename}`);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
      e.target.value = ""; // 清空 input，允许重复上传同一文件
    }
  }

  // ── 问答处理 ──
  async function handleChat(e) {
    e.preventDefault(); // 阻止表单默认刷新页面
    if (!question.trim()) return;

    setError("");
    setAnswer("");
    setSources([]);
    setLoading(true);
    try {
      const data = await chat(question);
      setAnswer(data.answer);
      setSources(data.sources || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page">
      <h1>Local-LlamaRAG</h1>
      <p className="subtitle">本地文档智能问答</p>

      {/* ── 上传区 ── */}
      <section className="card">
        <h2>上传文档</h2>
        <p className="hint">支持 PDF / TXT，上传后自动入库</p>
        <label className="upload-btn">
          {loading ? "处理中..." : "选择文件上传"}
          <input
            type="file"
            accept=".pdf,.txt"
            onChange={handleUpload}
            disabled={loading}
            hidden
          />
        </label>
        {uploadMsg && <p className="success">{uploadMsg}</p>}
      </section>

      {/* ── 问答区 ── */}
      <section className="card">
        <h2>智能问答</h2>
        <form onSubmit={handleChat}>
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="例如：三亚有什么特色美食？"
            rows={3}
            disabled={loading}
          />
          <button type="submit" disabled={loading || !question.trim()}>
            {loading ? "思考中..." : "提问"}
          </button>
        </form>

        {answer && (
          <div className="answer-box">
            <h3>回答</h3>
            <p>{answer}</p>
          </div>
        )}

        {sources.length > 0 && (
          <div className="sources-box">
            <h3>参考来源</h3>
            <ul>
              {sources.map((name) => (
                <li key={name}>{name}</li>
              ))}
            </ul>
          </div>
        )}
      </section>

      {error && <p className="error">{error}</p>}
    </div>
  );
}