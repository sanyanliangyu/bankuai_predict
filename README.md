# A股板块轮动分析系统

## 项目简介
这是一个集数据抓取、实时分析、深度学习预测于一体的A股板块分析系统。系统能够实时监控A股各行业板块的表现，并利用LSTM神经网络模型对板块未来走势进行预测，帮助投资者把握板块轮动机会。

## 核心功能
- **实时数据监控**: 实时抓取A股各行业板块的涨跌幅、资金流向、市值等关键指标
- **龙头股识别**: 自动识别各板块的领涨龙头股票
- **AI趋势预测**: 基于LSTM深度学习模型预测板块未来1日/1周的走势变化
- **可视化看板**: 直观展示板块表现、K线图、预测结果和财经新闻
- **策略回测**: 提供历史数据回测功能，验证投资策略效果
- **财经新闻分析**: 整合最新财经资讯并提供情感分析

## 技术架构

### 后端技术栈
- **框架**: FastAPI (高性能Web框架)
- **数据获取**: AkShare (专业的金融数据接口)
- **数据处理**: Pandas, NumPy
- **机器学习**: PyTorch, Scikit-learn
- **深度学习模型**: LSTM (长短期记忆神经网络)
- **调度任务**: APScheduler
- **数据库**: SQLAlchemy (支持多种数据库)

### 前端技术栈
- **框架**: Vue.js 3
- **UI组件**: Bootstrap 5
- **图表库**: ECharts
- **HTTP客户端**: Axios

### 主要依赖
- fastapi>=0.100.0
- uvicorn>=0.22.0
- akshare>=1.10.0
- pandas>=2.0.0
- numpy>=1.24.0
- scikit-learn>=1.3.0
- pytorch
- jieba, beautifulsoup4

## API接口
- `GET /api/sectors/realtime` - 获取实时板块数据及预测结果
- `GET /api/sectors/{sector_name}/stocks` - 获取指定板块成分股
- `GET /api/sectors/{sector_name}/kline` - 获取板块K线数据
- `POST /api/sectors/{sector_name}/predict` - 预测指定板块走势
- `POST /api/sectors/{sector_name}/backtest` - 对指定板块进行策略回测
- `POST /api/sectors/update_predictions` - 更新全市场板块预测
- `GET /api/news/latest` - 获取最新财经新闻

## 快速开始

### 环境准备
1. 确保安装了 Python 3.8+
2. 克隆项目到本地

### 后端部署
1. 进入 `backend` 目录
2. 安装依赖: `pip install -r requirements.txt`
3. 如果需要PyTorch，请额外安装: `pip install torch`
4. 启动服务: `python app/main.py`
5. 访问API文档: `http://localhost:8000/docs`

### 前端使用
1. 直接打开 `frontend/index.html` 即可使用
2. 确保后端服务已启动（默认监听8000端口）

## 系统特色
1. **多时间维度分析**: 支持日K、周K、月K线图展示
2. **智能预测算法**: 使用LSTM模型捕捉时间序列特征
3. **批量预测能力**: 支持全市场板块同时预测
4. **实时数据更新**: 基于AkShare获取权威金融数据
5. **直观界面设计**: Vue.js + ECharts实现动态可视化

## 数据来源
- 东方财富行业板块数据
- 通达信行业分类
- 实时财经资讯

## 使用场景
- 板块轮动策略研究
- 行业配置优化
- 短期趋势预测
- 投资组合管理

## 注意事项
- 本系统仅供学习研究使用，不构成投资建议
- 投资有风险，入市需谨慎
- 请遵守相关法律法规，合理使用数据接口

## 开发计划
- [ ] 更多技术指标集成
- [ ] 个性化推荐算法
- [ ] 移动端适配
- [ ] 高级图表功能
- [ ] 社区交流功能

