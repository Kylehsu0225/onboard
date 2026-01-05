"""
=============================================================================
Flask Web 應用程式 - 新人 Onboarding 問答系統 (RAG 版本)
=============================================================================

這個檔案是整個問答系統的主程式入口點 (Entry Point)。
它使用 Flask 框架建立一個 Web 伺服器，提供以下功能：
    1. 網頁介面 - 讓使用者可以透過瀏覽器提問
    2. REST API - 提供程式化的問答介面
    3. RAG (Retrieval-Augmented Generation) 問答引擎整合

系統架構說明：
    - 前端：HTML/CSS/JavaScript (位於 templates/ 資料夾)
    - 後端：Flask Web 框架
    - 問答引擎：RAGEngine (基於向量檢索 + LLM 生成)

啟動方式：
    python app.py
    
訪問網址：
    http://localhost:5001
"""

# =============================================================================
# 模組導入區塊 (Import Section)
# =============================================================================

# Flask 核心模組
# - Flask: Web 應用程式的主類別，用於建立應用實例
# - render_template: 用於渲染 HTML 模板 (Jinja2 模板引擎)
# - request: 用於處理 HTTP 請求，取得客戶端傳送的資料
# - jsonify: 將 Python 字典轉換為 JSON 格式的 HTTP 回應
from flask import Flask, render_template, request, jsonify

# 導入自定義的 RAG 問答引擎
# RAGEngine 是核心問答邏輯，負責：
#   1. 將問題轉換為向量 (Embedding)
#   2. 在向量資料庫中搜尋相關文件
#   3. 使用 LLM (大型語言模型) 生成答案
from rag_engine import RAGEngine

# =============================================================================
# Flask 應用程式初始化
# =============================================================================

# 建立 Flask 應用程式實例
# __name__ 參數告訴 Flask 應用程式的根目錄位置
# Flask 會根據這個位置尋找 templates/ 和 static/ 資料夾
app = Flask(__name__)

# =============================================================================
# RAG 問答引擎初始化
# =============================================================================

# 在伺服器啟動時初始化 RAG 引擎
# 這個過程包含：
#   1. 載入知識庫文件
#   2. 建立向量索引 (Vector Index)
#   3. 初始化 LLM 連線 (如 OpenAI API)
# 注意：這個初始化過程可能需要幾秒鐘時間
print("正在初始化 RAG 問答系統...")
qa_engine = RAGEngine()  # 建立 RAG 引擎實例，全域變數供所有路由使用
print("系統準備就緒！")

# =============================================================================
# 路由定義區塊 (Route Definitions)
# =============================================================================
# Flask 使用裝飾器 (@app.route) 來定義 URL 路徑與處理函數的對應關係
# 每個路由函數負責處理特定 URL 的 HTTP 請求

@app.route('/')
def index():
    """
    首頁路由 - 處理根路徑 "/" 的 GET 請求
    
    功能說明：
        當使用者訪問 http://localhost:5001/ 時，
        這個函數會被呼叫，返回主頁面 HTML。
    
    回傳值：
        渲染後的 index.html 頁面，包含範例問題供使用者參考
    """
    # 從問答引擎取得範例問題列表
    # 這些問題會顯示在網頁上，幫助使用者了解可以問什麼
    sample_questions = qa_engine.get_sample_questions()
    
    # 使用 Jinja2 模板引擎渲染 HTML
    # render_template() 會在 templates/ 資料夾中尋找 index.html
    # sample_questions 會被傳入模板中供 JavaScript 使用
    return render_template('index.html', sample_questions=sample_questions)


@app.route('/api/ask', methods=['POST'])
def ask():
    """
    問答 API 端點 - 處理 "/api/ask" 的 POST 請求
    
    這是核心 API，負責接收使用者問題並返回答案。
    
    請求格式 (Request Body - JSON)：
        {
            "question": "使用者的問題文字"
        }
    
    回應格式 (Response - JSON)：
        成功時：
        {
            "success": True,
            "answer": "AI 生成的答案",
            "confidence": 0.85,        # 信心分數 (0-1)
            "sources": [...]           # 參考來源
        }
        
        失敗時：
        {
            "success": False,
            "answer": "錯誤訊息",
            "confidence": 0
        }
    
    處理流程：
        1. 從請求中取得 JSON 資料
        2. 驗證問題是否為空
        3. 呼叫 RAG 引擎處理問題
        4. 返回 JSON 格式的答案
    """
    # 解析客戶端傳送的 JSON 請求內容
    # request.get_json() 會自動解析 Content-Type: application/json 的請求
    data = request.get_json()
    
    # 從 JSON 資料中取得 "question" 欄位
    # 如果欄位不存在，使用空字串作為預設值
    question = data.get('question', '')
    
    # 輸入驗證：檢查問題是否為空白
    # strip() 會移除前後空白，確保不是只有空格的輸入
    if not question.strip():
        # 如果問題為空，返回錯誤回應
        return jsonify({
            'success': False,
            'answer': '請輸入問題',
            'confidence': 0  # 信心分數為 0 表示沒有有效答案
        })
    
    # 呼叫 RAG 引擎的 ask() 方法處理問題
    # 這會進行：
    #   1. 問題向量化
    #   2. 相似度搜尋找出相關文件
    #   3. 使用 LLM 基於相關文件生成答案
    result = qa_engine.ask(question)
    
    # 將結果轉換為 JSON 格式並返回給客戶端
    return jsonify(result)


@app.route('/api/topics')
def topics():
    """
    主題列表 API 端點 - 處理 "/api/topics" 的 GET 請求
    
    功能說明：
        返回知識庫中所有可用的主題分類列表。
        前端可以用這個 API 來顯示知識庫涵蓋的主題範圍。
    
    回應格式 (Response - JSON)：
        {
            "topics": ["公司介紹", "福利制度", "請假規定", ...]
        }
    """
    # 延遲導入 (Lazy Import) - 只在需要時才載入模組
    # 這可以減少應用程式啟動時間
    from knowledge_base import get_topics
    
    # 取得主題列表並以 JSON 格式返回
    return jsonify({'topics': get_topics()})


@app.route('/api/reload', methods=['POST'])
def reload_knowledge():
    """
    重新載入知識庫 API 端點 - 處理 "/api/reload" 的 POST 請求
    
    功能說明：
        當知識庫文件 (knowledge_base.py) 內容更新後，
        可以呼叫這個 API 讓系統重新載入，無需重啟伺服器。
    
    使用場景：
        - 管理員更新了知識庫內容
        - 需要即時反映最新的知識而不中斷服務
    
    回應格式 (Response - JSON)：
        {
            "success": True,
            "message": "知識庫已重新載入"
        }
    
    注意事項：
        - 這個操作會重建向量索引，可能需要幾秒鐘
        - 建議在低流量時段執行
    """
    # 呼叫 RAG 引擎的重新載入方法
    # 這會重新讀取知識庫並更新向量索引
    qa_engine.reload_knowledge()
    
    # 返回成功訊息
    return jsonify({'success': True, 'message': '知識庫已重新載入'})


# =============================================================================
# 主程式入口點 (Main Entry Point)
# =============================================================================

# 這個條件判斷確保只有直接執行此檔案時才會啟動伺服器
# 如果這個模組被其他程式 import，則不會執行以下程式碼
# 這是 Python 的標準做法，用於區分「直接執行」和「被導入」兩種情況
if __name__ == '__main__':
    # 印出啟動訊息，提供使用者必要的資訊
    print("\n" + "="*50)
    print("🚀 新人 Onboarding 問答系統 (RAG 版) 已啟動！")
    print("📍 請開啟瀏覽器訪問: http://localhost:5001")
    print("="*50 + "\n")
    
    # 啟動 Flask 開發伺服器
    # 參數說明：
    #   - debug=True: 開啟除錯模式
    #       * 程式碼修改後自動重新載入
    #       * 發生錯誤時顯示詳細的錯誤頁面
    #       * 注意：正式部署時應設為 False
    #   - host='0.0.0.0': 監聽所有網路介面
    #       * '0.0.0.0' 表示允許從任何 IP 訪問
    #       * '127.0.0.1' 則只允許本機訪問
    #   - port=5001: 使用 5001 連接埠
    #       * 預設是 5000，這裡改用 5001 避免衝突
    app.run(debug=True, host='0.0.0.0', port=5001)

