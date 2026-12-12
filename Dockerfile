# Container for the Streamlit app.
#   docker build -t air-quality-app .
#   docker run -p 8501:8501 air-quality-app   ->  http://localhost:8501
FROM python:3.11-slim

# libgomp1 is needed by LightGBM, which PyCaret imports
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY .streamlit/ .streamlit/
COPY air_quality/ air_quality/
COPY app/ app/
COPY models/ models/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0"]
