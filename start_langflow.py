"""
Windows 专用 Langflow 启动脚本（1.6.6）
- 修复 psycopg + ProactorEventLoop
- 避开 gunicorn / fcntl
- 支持 Debug
"""

import sys
import asyncio
import platform

# 1️⃣ 必须最先设置事件循环
if platform.system().lower() == "windows":
    asyncio.set_event_loop_policy(
        asyncio.WindowsSelectorEventLoopPolicy()
    )

# 2️⃣ 创建 FastAPI app（不要 import langflow.server）
from langflow.main import create_app

app = create_app()

# 3️⃣ 用 uvicorn 直接跑 app 实例
import uvicorn

if __name__ == "__main__":
    print("✅ Starting Langflow (Windows safe mode)")
    print(f"🐍 Python: {sys.executable}")

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=7860,
        env_file=".env",
        reload=False,   # Windows + DB 必须 False
        log_level="info",
    )
