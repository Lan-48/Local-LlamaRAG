// 封装 API 函数，让前端调用更简单

// 后端地址（开发阶段写死，以后可改成环境变量）
const API_BASE = "http://127.0.0.1:8000";

/**
 * 上传文件到 POST /upload
 * @param {File} file  浏览器 File 对象（来自 <input type="file">）
 */
export async function uploadFile(file) {
  // FormData：浏览器上传文件的标准格式
  const formData = new FormData();
  formData.append("file", file); // 字段名必须叫 file，和后端 File(...) 一致

  const res = await fetch(`${API_BASE}/upload`, {
    method: "POST",
    body: formData, // 注意：上传文件不要设 Content-Type，浏览器会自动加 boundary
  });

  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.detail || `上传失败 (${res.status})`);
  }
  return res.json();
}

/**
 * 问答 POST /chat
 * @param {string} question  用户问题
 */
export async function chat(question) {
  const res = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ question }), // 对应后端 ChatRequest
  });

  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.detail || `问答失败 (${res.status})`);
  }
  return res.json();
}
