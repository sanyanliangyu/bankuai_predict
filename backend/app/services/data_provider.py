"""
多数据源数据提供服务
支持东方财富(AkShare)、新浪财经、腾讯财经等多个数据源
实现自动故障转移机制
"""
import akshare as ak
import pandas as pd
import requests
import time
import json
import re
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any


class DataSourceBase(ABC):
    """数据源基类"""
    
    def __init__(self, name: str, timeout: int = 10):
        self.name = name
        self.timeout = timeout
        self.last_error: Optional[str] = None
        self.error_count = 0
        self.last_success_time: Optional[datetime] = None
    
    @abstractmethod
    def get_sector_list(self) -> pd.DataFrame:
        """获取板块列表"""
        pass
    
    @abstractmethod
    def get_sector_stocks(self, sector_name: str) -> pd.DataFrame:
        """获取板块成分股"""
        pass
    
    @abstractmethod
    def get_sector_history(self, sector_name: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取板块历史数据"""
        pass
    
    def mark_success(self):
        """标记成功"""
        self.error_count = 0
        self.last_error = None
        self.last_success_time = datetime.now()
    
    def mark_error(self, error: str):
        """标记错误"""
        self.error_count += 1
        self.last_error = error
        print(f"[{self.name}] 错误({self.error_count}): {error[:100]}")
    
    def is_healthy(self) -> bool:
        """检查数据源是否健康 - 连续失败2次即认为不健康"""
        return self.error_count < 2


class EastMoneyDataSource(DataSourceBase):
    """东方财富数据源 (通过AkShare)"""
    
    def __init__(self):
        super().__init__("东方财富")
    
    def get_sector_list(self) -> pd.DataFrame:
        try:
            df = ak.stock_board_industry_name_em()
            df_sorted = df.sort_values(by="涨跌幅", ascending=False)
            result = df_sorted[["板块名称", "板块代码", "涨跌幅", "最新价", "涨跌额", "总市值", "换手率", "领涨股票", "领涨股票-涨跌幅"]]
            self.mark_success()
            return result
        except Exception as e:
            self.mark_error(str(e))
            return pd.DataFrame()
    
    def get_sector_stocks(self, sector_name: str) -> pd.DataFrame:
        try:
            df = ak.stock_board_industry_cons_em(symbol=sector_name)
            df_sorted = df.sort_values(by="涨跌幅", ascending=False)
            self.mark_success()
            return df_sorted
        except Exception as e:
            self.mark_error(str(e))
            return pd.DataFrame()
    
    def get_sector_history(self, sector_name: str, start_date: str, end_date: str) -> pd.DataFrame:
        max_retries = 3
        last_error = None
        for attempt in range(max_retries):
            try:
                df = ak.stock_board_industry_hist_em(
                    symbol=sector_name, 
                    start_date=start_date, 
                    end_date=end_date, 
                    adjust="qfq"
                )
                if not df.empty:
                    self.mark_success()
                    return df
                if attempt < max_retries - 1:
                    time.sleep(0.5)
            except Exception as e:
                last_error = str(e)
                if attempt < max_retries - 1:
                    time.sleep(1)
        # 只在所有重试都失败后才标记一次错误
        if last_error:
            self.mark_error(last_error)
        return pd.DataFrame()


class THSDataSource(DataSourceBase):
    """同花顺数据源 - 支持板块列表、历史K线、板块概览"""
    
    def __init__(self):
        super().__init__("同花顺")
        self._sector_code_map = {}  # 板块名称到代码的映射
    
    def _load_sector_codes(self):
        """加载板块代码映射"""
        if self._sector_code_map:
            return
        try:
            df = ak.stock_board_industry_name_ths()
            for _, row in df.iterrows():
                self._sector_code_map[row['name']] = row['code']
        except Exception as e:
            print(f"[同花顺] 加载板块代码失败: {e}")
    
    def get_sector_list(self) -> pd.DataFrame:
        """获取同花顺行业板块数据"""
        try:
            df = ak.stock_board_industry_summary_ths()
            if df.empty:
                self.mark_error("同花顺板块数据为空")
                return pd.DataFrame()
            
            # 重命名列以匹配标准格式
            df = df.rename(columns={
                '板块': '板块名称',
                '涨跌幅': '涨跌幅',
                '领涨股': '领涨股票',
                '领涨股-涨跌幅': '领涨股票-涨跌幅',
                '总成交额': '总市值',
                '净流入': '换手率'
            })
            
            # 添加缺失列
            if '板块代码' not in df.columns:
                df['板块代码'] = None
            if '最新价' not in df.columns:
                df['最新价'] = df.get('均价', None)
            if '涨跌额' not in df.columns:
                df['涨跌额'] = None
            
            # 处理涨跌幅（去掉%符号）
            if '涨跌幅' in df.columns:
                df['涨跌幅'] = pd.to_numeric(df['涨跌幅'].astype(str).str.replace('%', ''), errors='coerce')
            if '领涨股票-涨跌幅' in df.columns:
                df['领涨股票-涨跌幅'] = pd.to_numeric(df['领涨股票-涨跌幅'].astype(str).str.replace('%', ''), errors='coerce')
            
            # 按涨跌幅排序
            df = df.sort_values(by='涨跌幅', ascending=False)
            
            # 加载代码映射
            self._load_sector_codes()
            
            self.mark_success()
            return df[['板块名称', '板块代码', '涨跌幅', '最新价', '涨跌额', '总市值', '换手率', '领涨股票', '领涨股票-涨跌幅']]
        except Exception as e:
            self.mark_error(str(e))
            return pd.DataFrame()
    
    def get_sector_stocks(self, sector_name: str) -> pd.DataFrame:
        """获取板块成分股 - 同花顺不支持成分股列表"""
        # 同花顺没有成分股API，返回空让系统尝试其他数据源
        return pd.DataFrame()
    
    def get_sector_history(self, sector_name: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取同花顺板块历史K线数据"""
        try:
            df = ak.stock_board_industry_index_ths(
                symbol=sector_name,
                start_date=start_date,
                end_date=end_date
            )
            if not df.empty:
                # 重命名列以匹配标准格式
                df = df.rename(columns={
                    '开盘价': '开盘',
                    '收盘价': '收盘',
                    '最高价': '最高',
                    '最低价': '最低',
                    '成交量': '成交量',
                    '成交额': '成交额'
                })
                # 计算涨跌幅
                df['涨跌幅'] = df['收盘'].pct_change() * 100
                df['涨跌幅'] = df['涨跌幅'].fillna(0)
                self.mark_success()
                return df
        except Exception as e:
            self.mark_error(str(e))
        return pd.DataFrame()


class SinaDataSource(DataSourceBase):
    """新浪财经数据源"""
    
    def __init__(self):
        super().__init__("新浪财经")
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
            'Referer': 'https://finance.sina.com.cn/'
        }
    
    def get_sector_list(self) -> pd.DataFrame:
        """获取新浪行业板块数据"""
        try:
            # 新浪行业板块接口
            url = "https://vip.stock.finance.sina.com.cn/q/view/newSinaHy.php"
            resp = requests.get(url, headers=self.headers, timeout=self.timeout)
            resp.encoding = 'gbk'
            
            # 解析返回的JavaScript数据
            text = resp.text
            # 提取板块数据
            pattern = r'var defined_plate = {([^}]+)}'
            match = re.search(pattern, text)
            
            if not match:
                # 备用方案：使用AkShare的新浪接口
                df = ak.stock_sector_spot()
                if not df.empty:
                    df = df.rename(columns={
                        '板块': '板块名称',
                        '涨幅': '涨跌幅'
                    })
                    # 添加缺失的列
                    for col in ['板块代码', '最新价', '涨跌额', '总市值', '换手率', '领涨股票', '领涨股票-涨跌幅']:
                        if col not in df.columns:
                            df[col] = None
                    self.mark_success()
                    return df
            
            self.mark_error("无法解析新浪板块数据")
            return pd.DataFrame()
            
        except Exception as e:
            self.mark_error(str(e))
            return pd.DataFrame()
    
    def get_sector_stocks(self, sector_name: str) -> pd.DataFrame:
        """获取板块成分股 - 新浪暂不支持按名称获取"""
        # 新浪接口需要特定的label格式，且目前不稳定
        # 返回空，让系统尝试其他数据源
        return pd.DataFrame()
    
    def get_sector_history(self, sector_name: str, start_date: str, end_date: str) -> pd.DataFrame:
        """新浪暂不支持板块历史数据，返回空"""
        return pd.DataFrame()


class TencentDataSource(DataSourceBase):
    """腾讯财经数据源"""
    
    def __init__(self):
        super().__init__("腾讯财经")
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
            'Referer': 'https://stockapp.finance.qq.com/'
        }
    
    def get_sector_list(self) -> pd.DataFrame:
        """获取腾讯行业板块数据"""
        try:
            # 腾讯板块列表接口
            url = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/rank/block"
            params = {
                'type': 'block',
                'market': 'hangye',
                'way': 'desc',
                'count': 100
            }
            resp = requests.get(url, params=params, headers=self.headers, timeout=self.timeout)
            data = resp.json()
            
            if data.get('code') == 0 and data.get('data'):
                items = data['data'].get('block_infos', [])
                records = []
                for item in items:
                    records.append({
                        '板块名称': item.get('block_name', ''),
                        '板块代码': item.get('block_code', ''),
                        '涨跌幅': float(item.get('block_chg', 0)),
                        '最新价': float(item.get('block_price', 0)),
                        '涨跌额': float(item.get('block_pricechange', 0)),
                        '总市值': None,
                        '换手率': float(item.get('block_turnover', 0)),
                        '领涨股票': item.get('leader_code', ''),
                        '领涨股票-涨跌幅': float(item.get('leader_chg', 0))
                    })
                df = pd.DataFrame(records)
                df = df.sort_values(by='涨跌幅', ascending=False)
                self.mark_success()
                return df
            
            self.mark_error("腾讯接口返回数据异常")
            return pd.DataFrame()
            
        except Exception as e:
            self.mark_error(str(e))
            return pd.DataFrame()
    
    def get_sector_stocks(self, sector_name: str) -> pd.DataFrame:
        """腾讯暂不支持按名称获取成分股"""
        return pd.DataFrame()
    
    def get_sector_history(self, sector_name: str, start_date: str, end_date: str) -> pd.DataFrame:
        """腾讯暂不支持板块历史数据"""
        return pd.DataFrame()


class DataService:
    """
    多数据源数据服务
    支持自动故障转移
    """
    
    def __init__(self):
        # 初始化多个数据源，按优先级排序
        self.data_sources: List[DataSourceBase] = [
            EastMoneyDataSource(),  # 主数据源 - 东方财富
            THSDataSource(),        # 备用数据源1 - 同花顺(支持K线)
            SinaDataSource(),       # 备用数据源2 - 新浪财经
            TencentDataSource(),    # 备用数据源3 - 腾讯财经
        ]
        self.current_source_index = 0
        self.retry_interval = 60  # 失败数据源重试间隔(秒)
        self._last_retry_time: Dict[str, datetime] = {}
    
    def _get_available_sources(self) -> List[DataSourceBase]:
        """获取可用的数据源列表"""
        available = []
        now = datetime.now()
        
        for source in self.data_sources:
            if source.is_healthy():
                available.append(source)
            else:
                # 检查是否可以重试
                last_retry = self._last_retry_time.get(source.name)
                if last_retry is None or (now - last_retry).seconds > self.retry_interval:
                    print(f"[DataService] {source.name} 重试恢复中...")
                    source.error_count = 0  # 重置错误计数
                    self._last_retry_time[source.name] = now
                    available.append(source)
                else:
                    print(f"[DataService] {source.name} 不健康(错误数:{source.error_count}), 跳过")
        
        if not available:
            print(f"[DataService] 警告: 所有数据源都不可用，使用主数据源重试")
            return self.data_sources[:1]
        
        return available
    
    def get_realtime_sector_performance(self) -> pd.DataFrame:
        """
        获取实时板块涨幅情况
        自动尝试多个数据源
        """
        sources = self._get_available_sources()
        
        for source in sources:
            print(f"[DataService] 尝试从 {source.name} 获取板块数据...")
            df = source.get_sector_list()
            if not df.empty:
                print(f"[DataService] 成功从 {source.name} 获取到 {len(df)} 个板块")
                return df
        
        print("[DataService] 所有数据源均失败")
        return pd.DataFrame()
    
    def get_sector_constituent_stocks(self, sector_name: str) -> pd.DataFrame:
        """
        获取特定板块的成分股
        """
        sources = self._get_available_sources()
        
        for source in sources:
            print(f"[DataService] 尝试从 {source.name} 获取 {sector_name} 成分股...")
            df = source.get_sector_stocks(sector_name)
            if not df.empty:
                print(f"[DataService] 成功从 {source.name} 获取 {sector_name} 成分股 ({len(df)}只)")
                return df
            else:
                print(f"[DataService] {source.name} 未能获取成分股数据")
        
        print(f"[DataService] 所有数据源均无法获取 {sector_name} 成分股")
        return pd.DataFrame()
    
    def get_sector_history(self, sector_name: str, start_date: str, end_date: str) -> pd.DataFrame:
        """
        获取板块的历史行情数据
        """
        sources = self._get_available_sources()
        
        for source in sources:
            print(f"[DataService] 尝试从 {source.name} 获取 {sector_name} 历史数据...")
            df = source.get_sector_history(sector_name, start_date, end_date)
            if not df.empty:
                print(f"[DataService] 成功从 {source.name} 获取 {sector_name} 历史数据 ({len(df)}条)")
                return df
            else:
                print(f"[DataService] {source.name} 未能获取历史数据")
        
        print(f"[DataService] 所有数据源均无法获取 {sector_name} 历史数据")
        return pd.DataFrame()
    
    def get_sector_kline(self, sector_name: str, period: str = "daily", limit: int = 200) -> List[Dict]:
        """
        获取板块K线数据，支持 daily, weekly, monthly
        """
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=365*2)).strftime("%Y%m%d")

        try:
            df = self.get_sector_history(sector_name, start_date, end_date)
            if df.empty:
                # 尝试缩短时间范围
                start_date_short = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
                df = self.get_sector_history(sector_name, start_date_short, end_date)
                if df.empty:
                    return []

            df['日期'] = pd.to_datetime(df['日期'])
            df.set_index('日期', inplace=True)

            if period == 'daily':
                resampled = df
            else:
                rule = 'W' if period == 'weekly' else 'ME'
                agg_dict = {
                    '开盘': 'first',
                    '收盘': 'last',
                    '最高': 'max',
                    '最低': 'min',
                    '成交量': 'sum',
                    '涨跌幅': lambda x: (x.iloc[-1] + 100) / (x.iloc[0] + 100) * 100 - 100 if len(x) > 0 else 0
                }
                valid_agg = {k: v for k, v in agg_dict.items() if k in df.columns}
                resampled = df.resample(rule).agg(valid_agg).dropna()

            result = resampled.tail(limit).reset_index()
            result['日期'] = result['日期'].dt.strftime('%Y-%m-%d')

            return result.to_dict(orient='records')

        except Exception as e:
            print(f"Error generating kline for {sector_name}: {e}")
            return []
    
    def get_data_source_status(self) -> List[Dict[str, Any]]:
        """获取所有数据源状态"""
        status = []
        for source in self.data_sources:
            status.append({
                'name': source.name,
                'healthy': source.is_healthy(),
                'error_count': source.error_count,
                'last_error': source.last_error,
                'last_success': source.last_success_time.isoformat() if source.last_success_time else None
            })
        return status


if __name__ == "__main__":
    service = DataService()
    
    print("=== 测试多数据源 ===")
    df = service.get_realtime_sector_performance()
    print(f"获取到 {len(df)} 个板块")
    if not df.empty:
        print(df[['板块名称', '涨跌幅']].head(5))
    
    print("\n=== 数据源状态 ===")
    for s in service.get_data_source_status():
        print(f"{s['name']}: 健康={s['healthy']}, 错误数={s['error_count']}")
