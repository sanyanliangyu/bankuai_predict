import requests
import re
import jieba
import pandas as pd
from datetime import datetime
from .data_provider import DataService

class NewsService:
    def __init__(self):
        # 简单的金融情感词典
        self.pos_words = set(['上涨', '大涨', '暴涨', '利好', '突破', '新高', '增长', '盈利', '买入', '增持', '牛市', '乐观', '复苏', '高开'])
        self.neg_words = set(['下跌', '大跌', '暴跌', '利空', '跌破', '新低', '亏损', '卖出', '减持', '熊市', '悲观', '衰退', '低开'])
        
        self.data_service = DataService()
        self.sector_list = []
        self._load_sectors()

    def _load_sectors(self):
        """加载板块列表，用于关键词匹配"""
        try:
            df = self.data_service.get_realtime_sector_performance()
            if not df.empty:
                self.sector_list = df['板块名称'].tolist()
        except Exception as e:
            print(f"Failed to load sector list: {e}")

    def get_latest_news(self, limit=20):
        """
        获取最新的财经新闻
        使用新浪财经 7x24 直播流 API (直接抓取，比 AkShare 稳定)
        """
        if not self.sector_list:
            self._load_sectors()
            
        try:
            return self.fetch_sina_live_news(limit)
        except Exception as e:
            print(f"Error fetching Sina news: {e}")
            return []

    def fetch_sina_live_news(self, limit=20):
        """
        直接抓取新浪财经 7x24 API
        """
        # 财经直播间 ID = 152
        url = "https://zhibo.sina.com.cn/api/zhibo/feed"
        params = {
            "page": 1,
            "page_size": limit,
            "zhibo_id": 152, 
            "tag_id": 0, 
            "type": 0,
        }
        
        try:
            resp = requests.get(url, params=params, timeout=5)
            if resp.status_code != 200:
                return []
                
            data = resp.json()
            if "result" not in data or "data" not in data["result"] or "feed" not in data["result"]["data"]:
                return []
                
            feeds = data["result"]["data"]["feed"]["list"]
            
            news_list = []
            for item in feeds:
                # 提取纯文本内容
                content_html = item.get('rich_text', '')
                content = re.sub(r'<[^>]+>', '', content_html).strip()
                time_str = item.get('create_time', '') # Format: YYYY-MM-DD HH:MM:SS

                sentiment_score = self.analyze_sentiment(content)
                related_sectors = self.find_related_sectors(content)
                
                news_item = {
                    'time': time_str,
                    'content': content,
                    'sentiment': sentiment_score,
                    'sentiment_label': self.get_sentiment_label(sentiment_score),
                    'related_sectors': related_sectors
                }
                news_list.append(news_item)
                
            return news_list
            
        except Exception as e:
            print(f"Failed to fetch sina news: {e}")
            return []

    def find_related_sectors(self, text):
        """
        在新闻中查找提及的板块
        """
        found = []
        if not self.sector_list or not isinstance(text, str):
            return found
            
        for sector in self.sector_list:
            if sector in text:
                found.append(sector)
                
        return found[:3] # Limit to top 3

    def analyze_sentiment(self, text):
        """
        简单的基于词典的情感分析
        """
        words = jieba.lcut(text)
        score = 0
        for word in words:
            if word in self.pos_words:
                score += 1
            elif word in self.neg_words:
                score -= 1
        return score

    def get_sentiment_label(self, score):
        if score > 0:
            return "利好"
        elif score < 0:
            return "利空"
        else:
            return "中性"

if __name__ == "__main__":
    service = NewsService()
    print("正在获取最新财经快讯...")
    news = service.get_latest_news(limit=5)
    for item in news:
        print(f"[{item['time']}] {item['sentiment_label']}: {item['content'][:30]}... Sectors: {item['related_sectors']}")
