# Iris Full-Stack Classifier

A full-stack Iris flower classifier with a FastAPI backend, Streamlit web UI, and PostgreSQL inference logging. All three services run together with Docker Compose.

## Features

- Enter sepal length, sepal width, petal length, and petal width in centimetres.
- Predict **setosa**, **versicolor**, or **virginica** with a scikit-learn Logistic Regression model.
- Save each successful prediction, all four input measurements, and a UTC timestamp in PostgreSQL.
- Inspect recent inference records through the API.
- Persist PostgreSQL data in a named Docker volume.

## Run the full stack

Requirements: Docker Engine and the Docker Compose plugin.

1. Create the local API environment file from the example:

   ```bash
   cp api/.env.example api/.env
   ```

   On Windows PowerShell, use `Copy-Item api/.env.example api/.env`.

2. From the project root, build and start all services:

   ```bash
   docker compose up --build
   ```

3. Open the app and API endpoints:

   - Streamlit UI: <http://localhost:8501>
   - FastAPI docs: <http://localhost:8000/docs>
   - API health: <http://localhost:8000/health>
   - Recent inference logs: <http://localhost:8000/predictions>

The Streamlit container calls the API at `http://api:8000` over the Compose network. It uses the Compose service name `api`, not `localhost`.

To stop the services, press `Ctrl+C` and run `docker compose down`. To remove the database volume as well (this permanently deletes saved inference history), run `docker compose down -v`.

## API

### `POST /predict`

Request body:

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

Example response:

```json
{
  "prediction": "setosa",
  "inference_id": 1
}
```

All four values are measured in centimetres and must be greater than zero. The API rejects unknown fields and out-of-range values.

### `GET /predictions?limit=20`

Returns up to 100 of the most recent successful predictions, including the measurements and timestamp. `limit` must be between 1 and 100.

### `GET /health`

Returns the API and database health status. The Compose health check uses this endpoint before starting the UI.

## Database configuration

The project uses the official lightweight `postgres:16-alpine` image. PostgreSQL data is stored in the named volume `postgres_data` and survives container recreation.

`api/.env` supplies `DATABASE_URL` to the API, for example:

```env
DATABASE_URL=postgresql://postgres:postgres@db:5432/iris
```

The database name, username, and password in `api/.env` must match `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD` in `compose.yaml`. The example values are for local development only; change them before using the project in a shared or production environment. The actual `api/.env` file is ignored by Git and excluded from the API image.

## Verify inference logging

1. Start the stack with `docker compose up --build`.
2. Submit a measurement in the Streamlit UI.
3. Open <http://localhost:8000/predictions> and verify that the prediction appears.
4. Open <http://localhost:8000/docs> to test the API interactively.

You can also inspect PostgreSQL directly:

```bash
docker compose exec db psql -U postgres -d iris -c \
  'SELECT id, sepal_length, sepal_width, petal_length, petal_width, predicted_species, created_at FROM inference_logs ORDER BY id DESC;'
```

## Run tests locally

The API tests use an isolated SQLite database, so Docker and PostgreSQL are not needed for the test suite. From the project root:

```bash
pip install -r api/requirements.txt -r tests/requirements.txt
pytest -q
```

## Project structure

```text
.
├── api/
│   ├── .env.example
│   ├── Dockerfile
│   ├── database.py
│   ├── main.py
│   └── requirements.txt
├── ui/
│   ├── Dockerfile
│   ├── app.py
│   └── requirements.txt
├── tests/
│   ├── requirements.txt
│   └── test_api.py
├── compose.yaml
└── README.md
```
