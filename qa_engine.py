# 問答引擎模組
# 使用 Hugging Face 模型進行問答

from transformers import pipeline
from knowledge_base import get_all_context, KNOWLEDGE_BASE

class QAEngine:
    def __init__(self, model_name="mrm8488/bert-multi-cased-finetuned-xquadv1"):
        """
        初始化問答引擎
        使用多語言 mBERT 模型以支援中文問答
        """
        print("載入問答模型中...")
        self.qa_pipeline = pipeline("question-answering", model=model_name)
        self.context = get_all_context()
        print("模型載入完成！")
        
        # 問題關鍵字與話題對應
        self.topic_keywords = {
            "請假": "請假規定",
            "假": "請假規定",
            "休假": "請假規定",
            "年假": "請假規定",
            "特休": "請假規定",
            "病假": "請假規定",
            "事假": "請假規定",
            "婚假": "請假規定",
            "喪假": "請假規定",
            "上班": "公司制度",
            "時間": "公司制度",
            "加班": "公司制度",
            "遲到": "公司制度",
            "薪資": "薪資發放",
            "薪水": "薪資發放",
            "發薪": "薪資發放",
            "加班費": "薪資發放",
            "福利": "福利政策",
            "保險": "福利政策",
            "年終": "福利政策",
            "獎金": "福利政策",
            "健檢": "福利政策",
            "旅遊": "福利政策",
            "禮金": "福利政策",
            "電腦": "IT設備",
            "密碼": "IT設備",
            "VPN": "IT設備",
            "信箱": "IT設備",
            "IT": "IT設備",
            "筆電": "IT設備",
            "培訓": "培訓制度",
            "訓練": "培訓制度",
            "課程": "培訓制度",
        }
    
    def _find_related_topic(self, question):
        """根據問題找出相關主題"""
        for keyword, topic in self.topic_keywords.items():
            if keyword in question:
                return topic
        return None
    
    def _get_topic_context(self, topic):
        """取得特定主題的完整內容"""
        return KNOWLEDGE_BASE.get(topic, "")
    
    def _humanize_answer(self, raw_answer, question, topic):
        """將簡短答案轉換為人性化回答"""
        
        # 根據問題類型生成開場白
        greetings = {
            "怎麼": "關於這個問題，讓我來說明一下：",
            "如何": "好的，讓我告訴您：",
            "什麼": "讓我為您解答：",
            "幾": "根據公司規定：",
            "多少": "根據公司規定：",
            "可以": "根據公司規定：",
            "能不能": "關於這點：",
        }
        
        greeting = "好的，讓我為您說明："
        for key, value in greetings.items():
            if key in question:
                greeting = value
                break
        
        # 獲取相關主題的詳細內容
        topic_detail = ""
        if topic:
            topic_content = self._get_topic_context(topic).strip()
            # 按換行分割成行，過濾空行
            lines = [line.strip() for line in topic_content.split('\n') if line.strip()]
            
            # 從問題中提取關鍵字（去除常見的虛詞）
            stop_words = set('？?嗎呢的是有在於到和與或者了啊呀吧什麼怎麼如何')
            question_keywords = [char for char in question if char not in stop_words]
            # 組合成可能的詞組（2-4字）
            keywords = []
            for i in range(len(question_keywords)):
                for j in range(2, 5):
                    if i + j <= len(question_keywords):
                        keywords.append(''.join(question_keywords[i:i+j]))
            
            # 找出包含問題關鍵字或 AI 答案的相關句子
            related_lines = []
            for line in lines:
                # 如果這行包含 AI 模型找到的答案
                if raw_answer in line:
                    related_lines.append(line)
                # 或者包含問題的關鍵字
                elif any(kw in line for kw in keywords if len(kw) >= 2):
                    if line not in related_lines:
                        related_lines.append(line)
            
            # 如果找到相關句子，使用它們
            if related_lines:
                topic_detail = '\n'.join(related_lines)
            else:
                # 沒找到特定相關句子，使用 AI 模型的原始答案
                topic_detail = ""
        
        # 組合人性化回答
        if topic_detail:
            # 將主題標題加入
            topic_title = f"📋 **{topic}**" if topic else ""
            humanized = f"{greeting}\n\n{topic_title}\n\n{topic_detail}"
        else:
            # 根據問題類型組織答案
            if "幾" in question or "多少" in question:
                humanized = f"{greeting}\n\n答案是 **{raw_answer}**。\n\n如需更多詳細資訊，歡迎繼續提問！"
            elif "怎麼" in question or "如何" in question:
                humanized = f"{greeting}\n\n您需要 **{raw_answer}**。如有其他疑問，請隨時詢問！"
            else:
                humanized = f"{greeting}\n\n**{raw_answer}**\n\n還有其他問題嗎？"
        
        # 加上友善結尾
        endings = [
            "\n\n💡 還有其他問題嗎？隨時可以問我！",
            "\n\n📌 如需更多協助，歡迎繼續提問！",
            "\n\n😊 希望這個回答有幫助到您！"
        ]
        import random
        humanized += random.choice(endings)
        
        return humanized
    
    def _keyword_search_answer(self, question, topic):
        """
        用關鍵字匹配在知識庫中找到相關句子（作為 AI 模型的備用方案）
        """
        if not topic:
            return None
        
        topic_content = self._get_topic_context(topic).strip()
        lines = [line.strip() for line in topic_content.split('\n') if line.strip()]
        
        # 從問題中提取關鍵字
        stop_words = set('？?嗎呢的是有在於到和與或者了啊呀吧什麼怎麼如何辦')
        question_keywords = [char for char in question if char not in stop_words]
        
        # 組合成可能的詞組
        keywords = []
        for i in range(len(question_keywords)):
            for j in range(2, 5):
                if i + j <= len(question_keywords):
                    keywords.append(''.join(question_keywords[i:i+j]))
        
        # 找出匹配的句子
        matched_lines = []
        for line in lines:
            for kw in keywords:
                if len(kw) >= 2 and kw in line:
                    if line not in matched_lines:
                        matched_lines.append(line)
                    break
        
        if matched_lines:
            import random
            # 格式化輸出
            greeting = "好的，讓我為您說明："
            for key in ["怎麼", "如何"]:
                if key in question:
                    greeting = "關於這個問題，讓我來說明一下："
                    break
            
            topic_title = f"📋 **{topic}**"
            answer_content = '\n'.join(matched_lines)
            
            endings = [
                "\n\n💡 還有其他問題嗎？隨時可以問我！",
                "\n\n📌 如需更多協助，歡迎繼續提問！",
                "\n\n😊 希望這個回答有幫助到您！"
            ]
            
            return f"{greeting}\n\n{topic_title}\n\n{answer_content}{random.choice(endings)}"
        
        return None
    
    def ask(self, question, min_confidence=0.1):
        """
        回答問題
        
        Args:
            question: 使用者的問題
            min_confidence: 最低信心分數門檻
        
        Returns:
            dict: 包含 answer, confidence, success 的字典
        """
        try:
            # 找出相關主題
            topic = self._find_related_topic(question)
            
            result = self.qa_pipeline(
                question=question,
                context=self.context
            )
            
            # 即使 AI 信心分數低，也嘗試用關鍵字匹配找答案
            if result['score'] < min_confidence:
                # 如果找到相關主題，嘗試用關鍵字匹配
                if topic:
                    fallback_answer = self._keyword_search_answer(question, topic)
                    if fallback_answer:
                        return {
                            "answer": fallback_answer,
                            "confidence": 0.5,  # 給一個中等信心分數
                            "success": True
                        }
                
                return {
                    "answer": "🤔 抱歉，我不太確定這個問題的答案。\n\n建議您可以：\n1. 換個方式問問看\n2. 聯繫人資部門詢問\n\n人資分機：#1111",
                    "confidence": result['score'],
                    "success": False
                }
            
            # 將答案人性化
            humanized_answer = self._humanize_answer(
                result['answer'], 
                question, 
                topic
            )
            
            return {
                "answer": humanized_answer,
                "confidence": result['score'],
                "success": True
            }
        except Exception as e:
            return {
                "answer": f"❌ 發生錯誤：{str(e)}\n\n請稍後再試或聯繫 IT 部門。",
                "confidence": 0,
                "success": False
            }
        except Exception as e:
            return {
                "answer": f"❌ 發生錯誤：{str(e)}\n\n請稍後再試或聯繫 IT 部門。",
                "confidence": 0,
                "success": False
            }
    
    def update_context(self, new_context):
        """更新知識庫上下文"""
        self.context = new_context
    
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


# 測試用
if __name__ == "__main__":
    engine = QAEngine()
    
    test_questions = [
        "上班時間是幾點？",
        "請假怎麼申請？",
        "年假有幾天？"
    ]
    
    for q in test_questions:
        result = engine.ask(q)
        print(f"問：{q}")
        print(f"答：{result['answer']}")
        print(f"信心：{result['confidence']:.2%}\n")
        print("-" * 50)

