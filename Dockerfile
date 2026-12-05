FROM python:3.13.2-slim

# LightGBM needs the OpenMP runtime, which the slim image does not include
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONHASHSEED=0 MPLBACKEND=Agg PYTHONUNBUFFERED=1
WORKDIR /app

# install exact pinned versions first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pytest.ini .
COPY src ./src
COPY tests ./tests

# one command: generate data -> evaluate -> value demo bonds
CMD ["python", "-m", "src.run_all"]