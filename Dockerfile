FROM python:3.11-slim
WORKDIR /app
COPY service-requirements.txt .
RUN pip install --no-cache-dir -r service-requirements.txt && useradd --create-home app && mkdir /app/results && chown app /app/results
COPY models.py api.py client.py schemas.py ui.py ./
USER app
CMD ["python","-m","uvicorn","api:app","--host","0.0.0.0","--port","8000"]
