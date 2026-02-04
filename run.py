import os
import sys
import webbrowser
import time
import subprocess
import signal

def main():
    print("正在启动 A股板块轮动分析系统...")
    
    root_dir = os.path.dirname(os.path.abspath(__file__))
    backend_dir = os.path.join(root_dir, "backend")
    
    try:
        # 尝试清理占用 8000 端口的进程
        os.system("kill -9 $(lsof -t -i:8000) 2>/dev/null")
        
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"],
            cwd=backend_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        print(f"后端服务已启动 (PID: {process.pid})")
        print("等待服务就绪...")
        time.sleep(3) 
        
        url = "http://localhost:8000"
        print(f"正在打开浏览器: {url}")
        webbrowser.open(url)
        
        while True:
            output = process.stdout.readline()
            if output == '' and process.poll() is not None:
                break
            if output:
                print(output.strip())
                
    except KeyboardInterrupt:
        print("\n正在停止服务...")
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
        print("服务已停止")

if __name__ == "__main__":
    main()
