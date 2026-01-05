# RAG 問答引擎模組
# 使用 ChromaDB 向量搜尋 + OpenAI GPT 生成回答

import os
from dotenv import load_dotenv
from openai import OpenAI
from vector_store import VectorStore

# 載入環境變數
load_dotenv()


class RAGEngine:
    def __init__(self):
        """
        初始化 RAG 問答引擎
        """
        print("初始化 RAG 問答引擎...")
        
        # 初始化 OpenAI 客戶端
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # 初始化向量資料庫
        self.vector_store = VectorStore()
        
        # 系統提示詞
        self.system_prompt = """你是一個友善的公司新人 Onboarding 助手。
你的任務是根據提供的公司知識庫內容，回答新進員工的問題。

回答規則：
1. 根據提供的知識庫內容回答，不要編造不存在的資訊
2. 使用繁體中文回答
3. 回答要友善、專業，像在跟同事聊天
4. 如果知識庫沒有相關資訊，請誠實說不知道並建議聯繫人資部門
5. 回答要簡潔明瞭，不要太長"""
        
        print("RAG 問答引擎初始化完成！")
    
    def ask(self, question):
        """
        回答問題
        
        Args:
            question: 使用者的問題
        
        Returns:
            dict: 包含 answer, confidence, success 的字典
        """
        try:
            # 步驟 1: 從向量資料庫搜尋相關內容
            search_results = self.vector_store.search(question, n_results=5)
            
            if not search_results:
                return {
                    "answer": "🤔 抱歉，我目前沒有相關資訊。建議您聯繫人資部門詢問。\n\n人資分機：#1111",
                    "confidence": 0.0,
                    "success": False
                }
            
            # 步驟 2: 組合知識庫上下文
            context_parts = []
            topics_seen = set()
            for result in search_results:
                topic = result['topic']
                if topic not in topics_seen:
                    context_parts.append(f"【{topic}】")
                    topics_seen.add(topic)
                context_parts.append(f"- {result['document']}")
            
            context = "\n".join(context_parts)
            
            # 步驟 3: 使用 GPT 生成回答
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": f"""根據以下公司知識庫內容回答問題：

知識庫內容：
{context}

員工問題：{question}

請提供友善、專業的回答："""}
                ],
                temperature=0.7,
                max_tokens=500
            )
            
            answer = response.choices[0].message.content
            
            # 計算信心分數（基於搜尋結果的距離）
            avg_distance = sum(r.get('distance', 0) or 0 for r in search_results) / len(search_results)
            # 距離越小，信心越高（1 - distance）
            confidence = max(0, min(1, 1 - avg_distance))
            
            return {
                "answer": answer,
                "confidence": confidence,
                "success": True
            }
            
        except Exception as e:
            return {
                "answer": f"❌ 發生錯誤：{str(e)}\n\n請稍後再試或聯繫 IT 部門。",
                "confidence": 0,
                "success": False
            }
    
    def get_sample_questions(self):
        """取得範例問題"""
        return [
            "上班時間是幾點？",
            "請假怎麼申請？",
            "年假有幾天？",
            "加班費怎麼算？",
            "忘記密碼怎麼辦？",
            "年終獎金有多少？"
        ]
    
    def reload_knowledge(self):
        """重新載入知識庫"""
        self.vector_store.reload_knowledge()


# 測試用
if __name__ == "__main__":
    engine = RAGEngine()
    
    test_questions = [
        "忘記密碼怎麼辦？",
        "請假要提前幾天申請？",
        "年終獎金大概有多少？"
    ]
    
    for q in test_questions:
        print(f"\n問：{q}")
        result = engine.ask(q)
        print(f"答：{result['answer']}")
        print(f"信心：{result['confidence']:.2%}")
        print("-" * 50)
