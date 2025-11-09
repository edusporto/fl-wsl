# Use a Python version that matches the project's requirement (>=3.11)
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Set environment variables to prevent Python from writing pyc files to disc
# and to ensure output is sent straight to the terminal
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1

# Install system dependencies that might be needed by Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv, our project's package manager
RUN pip install uv

# Copy project definition and install dependencies using uv
COPY pyproject.toml ./
RUN uv pip install --system .

# Copy the rest of the application's source code
COPY . .

# Pre-download the MedMNIST dataset during the build to speed up container startup
# This is useful for the 'vision' task, but we'll default to disabled.
# RUN python -c "from data_utils import get_dataloaders; get_dataloaders(cid=0, dataset='pathmnist')"