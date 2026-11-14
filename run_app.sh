#!/bin/bash
# Startup script for RiceAI Full-Stack Web Application

echo "========================================================"
echo " Starting RiceAI: WBTL-ConvLSTM Web Application"
echo "========================================================"

# Activate python environment and start FastAPI Backend
echo "Starting FastAPI Backend on port 8000..."
python3 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload &
BACKEND_PID=$!

# Start Vite Frontend
echo "Starting Vite Frontend on port 5173..."
cd frontend && npm run dev &
FRONTEND_PID=$!

echo "--------------------------------------------------------"
echo " Backend API running at:  http://127.0.0.1:8000"
echo " Frontend App running at: http://127.0.0.1:5173"
echo "--------------------------------------------------------"
echo "Press Ctrl+C to stop both servers."

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null" EXIT
wait
