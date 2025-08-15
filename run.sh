#!/bin/bash

# Package Damage Triage System - Run Script

echo "📦 Package Damage Triage System"
echo "================================"

# Check if .env file exists
if [ ! -f .env ]; then
    echo "⚠️  No .env file found. Creating from template..."
    cp .env.example .env
    echo "Please edit .env and add your ANTHROPIC_API_KEY"
    exit 1
fi

# Load environment variables
export $(cat .env | grep -v '^#' | xargs)

# Check if API key is set
if [ -z "$ANTHROPIC_API_KEY" ] || [ "$ANTHROPIC_API_KEY" = "your_api_key_here" ]; then
    echo "❌ Error: ANTHROPIC_API_KEY not set in .env file"
    echo "Please edit .env and add your API key"
    exit 1
fi

# Install dependencies if needed
if [ ! -d ".venv" ]; then
    echo "📦 Installing dependencies with Poetry..."
    poetry install
fi

# Run the Streamlit app
echo "🚀 Starting Streamlit application..."
echo "Opening browser at http://localhost:8501"
poetry run streamlit run app.py