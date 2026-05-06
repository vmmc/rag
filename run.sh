#!/bin/bash

# activate venv
source venv/bin/activate

echo "🚀 Starting FastAPI backend..."
uvicorn backend.app.api.main:app --reload &
BACKEND_PID=$!

echo "🎨 Starting Streamlit frontend..."
streamlit run frontend/streamlit_app.py &
FRONTEND_PID=$!

echo "✅ Backend PID: $BACKEND_PID"
echo "✅ Frontend PID: $FRONTEND_PID"

# wait for both processes
wait $BACKEND_PID $FRONTEND_PID