# 向量資料庫模組
# 使用 ChromaDB 儲存和搜尋知識庫

import chromadb
from chromadb.utils import embedding_functions
import os
from dotenv import load_dotenv
from knowledge_base import KNOWLEDGE_BASE

# 載入環境變數
load_dotenv()


class VectorStore:
    def __init__(self):
        """
        初始化向量資料庫
        使用 OpenAI 的 embedding 模型
        """
        print("初始化向量資料庫...")
        
        # 建立 OpenAI embedding 函數
        self.embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY"),
            model_name="text-embedding-3-small"
        )
        
        # 建立持久化的 ChromaDB 客戶端
        self.client = chromadb.PersistentClient(path="./chroma_db")
        
        # 取得或建立 collection
        self.collection = self.client.get_or_create_collection(
            name="onboarding_knowledge",
            embedding_function=self.embedding_fn,
            metadata={"description": "公司 Onboarding 知識庫"}
        )
        
        # 如果 collection 是空的，載入知識庫
        if self.collection.count() == 0:
            self._load_knowledge_base()
        
        print(f"向量資料庫初始化完成！共有 {self.collection.count()} 條記錄")
    
    def _load_knowledge_base(self):
        """
        將知識庫內容載入到向量資料庫
        每一行作為一個獨立的文件
        """
        print("載入知識庫到向量資料庫...")
        
        documents = []
        metadatas = []
        ids = []
        
        doc_id = 0
        for topic, content in KNOWLEDGE_BASE.items():
            # 將內容按行分割
            lines = [line.strip() for line in content.strip().split('\n') if line.strip()]
            
            for line in lines:
                documents.append(line)
                metadatas.append({"topic": topic})
                ids.append(f"doc_{doc_id}")
                doc_id += 1
        
        # 批量加入到 collection
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"已載入 {len(documents)} 條知識到向量資料庫")
    
    def search(self, query, n_results=3):
        """
        搜尋最相關的知識庫內容
        
        Args:
            query: 搜尋查詢
            n_results: 返回結果數量
        
        Returns:
            list: 相關文件列表，每個包含 document 和 topic
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results
        )
        
        # 整理結果
        matched = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                matched.append({
                    "document": doc,
                    "topic": results['metadatas'][0][i]['topic'],
                    "distance": results['distances'][0][i] if results.get('distances') else None
                })
        
        return matched
    
    def reload_knowledge(self):
        """
        重新載入知識庫（當知識庫內容更新時使用）
        """
        # 刪除現有 collection
        self.client.delete_collection("onboarding_knowledge")
        
        # 重新建立
        self.collection = self.client.get_or_create_collection(
            name="onboarding_knowledge",
            embedding_function=self.embedding_fn,
            metadata={"description": "公司 Onboarding 知識庫"}
        )
        
        # 重新載入
        self._load_knowledge_base()


# 測試用
if __name__ == "__main__":
    store = VectorStore()
    
    # 測試搜尋
    test_queries = [
        "忘記密碼怎麼辦？",
        "請假要怎麼申請？",
        "年終獎金有多少？"
    ]
    
    for query in test_queries:
        print(f"\n問：{query}")
        results = store.search(query)
        print("相關結果：")
        for r in results:
            print(f"  [{r['topic']}] {r['document']}")
