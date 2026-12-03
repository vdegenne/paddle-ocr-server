# Paddle OCR Server

Serveur OCR basé sur [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), exposant une API HTTP avec FastAPI.

## Prérequis

- Python 3.13
- [uv](https://docs.astral.sh/uv/)

## Installation

### 1. Installer uv

Si `uv` n'est pas déjà installé, suivre les instructions officielles : https://docs.astral.sh/uv/getting-started/installation/

### 2. Installer les dépendances

Depuis la racine du projet :

```bash
uv sync
```

Cette commande crée automatiquement l'environnement virtuel `.venv` et installe les dépendances définies dans `pyproject.toml`, en respectant les versions verrouillées dans `uv.lock`.

PaddlePaddle est configuré pour utiliser sa distribution CPU officielle. Les autres dépendances sont récupérées depuis PyPI.

### 3. Vérifier l'installation

```bash
uv run python -c "import paddle; import paddleocr; print('PaddlePaddle:', paddle.__version__); print('PaddleOCR:', paddleocr.__version__)"
```

## Démarrage du serveur

Pour lancer le serveur en développement :

```bash
PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=False uv run uvicorn paddle_ocr_server.main:app --reload --port 8002
```

Le serveur est alors accessible à l'adresse `http://localhost:8002`.

La documentation interactive de l'API est disponible à l'adresse `http://localhost:8002/docs`.

La variable `PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=False` désactive l'utilisation par défaut de oneDNN, nécessaire avec la configuration CPU actuelle.

## Environnement de développement

Pour exécuter des commandes Python dans l'environnement du projet, utiliser `uv run` :

```bash
uv run python script.py
```

Pour activer manuellement l'environnement virtuel :

```bash
source .venv/bin/activate
```

Le répertoire `.venv` est un environnement local et ne doit pas être inclus dans le dépôt Git.
