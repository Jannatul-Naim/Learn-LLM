# NovaMart assistant API — build from the TOP folder:
#   docker build -f ch18_production/Dockerfile -t novamart-api .
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# CPU-only torch keeps the image small: the API only embeds queries; the LLM runs in Ollama/vLLM.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY ch18_production/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY llmbook/ llmbook/
COPY ch17_agents/ ch17_agents/
COPY ch18_production/ ch18_production/
COPY data/novamart_handbook/ data/novamart_handbook/
RUN useradd -m appuser && mkdir -p outputs && chown -R appuser /app
USER appuser
EXPOSE 8080
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')"
CMD ["uvicorn", "ch18_production.app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]
