# 🚀 新人 Onboarding 問答系統 (RAG 版)

基於 RAG (Retrieval-Augmented Generation) 技術的智慧問答系統，專為公司新人入職培訓設計。

## ✨ 功能特色

- **智慧問答**：使用 RAG 技術結合向量檢索與大型語言模型，提供精準的問答服務
- **知識庫管理**：可自訂知識庫內容，輕鬆擴充問答範圍
- **Web 介面**：美觀易用的網頁介面，新人可直接在瀏覽器中提問
- **REST API**：提供程式化介面，可整合至其他系統

## 🛠️ 技術架構

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Web 前端      │───▶│   Flask API     │───▶│   RAG Engine    │
│   (HTML/JS)     │    │   (app.py)      │    │                 │
└─────────────────┘    └─────────────────┘    └────────┬────────┘
                                                       │
                       ┌───────────────────────────────┼───────────────────────────────┐
                       │                               │                               │
                       ▼                               ▼                               ▼
              ┌─────────────────┐           ┌─────────────────┐           ┌─────────────────┐
              │  向量資料庫     │           │   知識庫        │           │   LLM API       │
              │  (ChromaDB)     │           │  (knowledge_    │           │  (OpenAI 等)    │
              │                 │           │   base.py)      │           │                 │
              └─────────────────┘           └─────────────────┘           └─────────────────┘
```

## 📁 專案結構

```
onboarding/
├── app.py              # Flask 主程式入口
├── rag_engine.py       # RAG 問答引擎
├── qa_engine.py        # 問答邏輯處理
├── vector_store.py     # 向量資料庫操作
├── knowledge_base.py   # 知識庫內容
├── templates/          # HTML 模板
│   └── index.html      # 前端頁面
├── .env.example        # 環境變數範例
├── .gitignore          # Git 忽略設定
└── README.md           # 專案說明文件
```

## 🚀 快速開始

### 1. 複製專案

```bash
git clone https://github.com/YOUR_USERNAME/onboarding.git
cd onboarding
```

### 2. 安裝依賴套件

```bash
pip install flask chromadb openai python-dotenv sentence-transformers
```

### 3. 設定環境變數

```bash
cp .env.example .env
# 編輯 .env 檔案，填入您的 API 金鑰
```

### 4. 啟動應用程式

```bash
python app.py
```

### 5. 開啟瀏覽器

訪問 [http://localhost:5001](http://localhost:5001)

## 📝 API 文件

### 問答 API

```http
POST /api/ask
Content-Type: application/json

{
    "question": "公司有哪些福利？"
}
```

**回應範例：**

```json
{
    "success": true,
    "answer": "公司提供多項福利包括...",
    "confidence": 0.85,
    "sources": ["福利制度"]
}
```

### 取得主題列表

```http
GET /api/topics
```

### 重新載入知識庫

```http
POST /api/reload
```

## 🔧 自訂知識庫

編輯 `knowledge_base.py` 檔案，加入您的知識內容：

```python
KNOWLEDGE_BASE = {
    "主題名稱": {
        "question": "問題",
        "answer": "答案"
    },
    # ... 更多知識
}
```

然後呼叫 `/api/reload` API 重新載入知識庫。

## 📄 授權條款

MIT License

## 🤝 貢獻

歡迎提交 Issue 或 Pull Request！
