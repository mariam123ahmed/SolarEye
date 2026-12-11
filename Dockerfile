FROM python:3.13-slim
WORKDIR /opt/solareye
COPY requirements.txt requirements-app.txt ./
RUN pip install --no-cache-dir -r requirements-app.txt
COPY src ./src
COPY data/*.py ./data/
COPY configs ./configs
COPY app ./app
COPY experiments/m04/candidate.py ./experiments/m04/candidate.py
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5)"
CMD ["streamlit", "run", "app/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

