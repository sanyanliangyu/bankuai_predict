from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from app.services.data_provider import DataService
from app.services.model_service import ModelService
from app.services.news_service import NewsService
from app.services.backtest_service import BacktestService
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os

app = FastAPI(
    title="A-Share Sector Rotation System",
    description="A system for real-time sector analysis, prediction, and leader identification.",
    version="0.1.0"
)

# 配置 CORS，允许前端访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 在生产环境中应限制为特定域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

data_service = DataService()
model_service = ModelService()
news_service = NewsService()
backtest_service = BacktestService()


@app.get("/api/news/latest")
def get_latest_news(limit: int = 20):
    """
    获取最新的财经新闻及情感分析
    """
    try:
        news = news_service.get_latest_news(limit=limit)
        return news
    except Exception as e:
         raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/sectors/realtime")
def get_realtime_sectors():
    """
    获取实时板块数据 + 预测结果
    """
    df = data_service.get_realtime_sector_performance()
    if df.empty:
        raise HTTPException(status_code=500, detail="Failed to fetch sector data")
    
    records = df.to_dict(orient="records")
    
    # 注入预测结果
    for record in records:
        sector_name = record['板块名称']
        pred = model_service.get_cached_prediction(sector_name)
        if pred:
            record['next_day_pred'] = pred.get('next_day')
            record['next_week_pred'] = pred.get('next_week')
        else:
            record['next_day_pred'] = None
            record['next_week_pred'] = None
            
    return records

@app.get("/api/sectors/{sector_name}/stocks")
def get_sector_stocks(sector_name: str):
    """
    获取指定板块的成分股（按涨跌幅排序），用于识别龙头
    """
    df = data_service.get_sector_constituent_stocks(sector_name)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"Sector '{sector_name}' not found or data unavailable")
    return df.to_dict(orient="records")

@app.get("/api/sectors/{sector_name}/kline")
def get_sector_kline(sector_name: str, period: str = "daily"):
    """
    获取板块K线数据
    period: daily, weekly, monthly
    """
    data = data_service.get_sector_kline(sector_name, period=period)
    if not data:
        raise HTTPException(status_code=404, detail="No kline data found")
    return data

@app.post("/api/sectors/update_predictions")
def update_all_predictions(background_tasks: BackgroundTasks):
    """
    触发后台任务：更新全市场板块预测
    """
    background_tasks.add_task(model_service.update_all_predictions)
    return {"status": "accepted", "message": "Batch prediction task started in background"}

@app.post("/api/sectors/{sector_name}/predict")
def predict_sector(sector_name: str):
    """
    预测指定板块下一个交易日的涨跌幅
    """
    try:
        # 确保模型已训练
        if sector_name not in model_service.models:
            model_service.train_sector_model(sector_name)
            
        prediction = model_service.predict_next_move(sector_name, days=1)
        if prediction is None:
             raise HTTPException(status_code=500, detail="Prediction failed (insufficient data)")
             
        return {
            "sector": sector_name,
            "predicted_change": prediction,
            "recommendation": "Bullish" if prediction > 0 else "Bearish"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/sectors/{sector_name}/backtest")
def run_backtest(sector_name: str):
    """
    对指定板块运行策略回测 (默认3个月)
    """
    try:
        result = backtest_service.run_backtest(sector_name, months=3)
        if result['status'] == 'error':
            raise HTTPException(status_code=400, detail=result['message'])
        return result
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/datasources/status")
def get_datasource_status():
    """
    获取所有数据源的状态
    """
    return data_service.get_data_source_status()

# 挂载前端静态文件 (必须放在最后)
current_dir = os.path.dirname(os.path.abspath(__file__))
frontend_dir = os.path.join(os.path.dirname(os.path.dirname(current_dir)), "frontend")

if os.path.exists(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
else:
    print(f"Warning: Frontend directory not found at {frontend_dir}")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
