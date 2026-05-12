# MLSession10

## Quick start

On Windows, run the project from the virtual environment that already has the dependencies installed:

```powershell
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
python train_model.py
python inference.py
python -m pytest -v
```

If you do not activate the virtual environment, `python inference.py` may use a different interpreter and fail with missing packages such as `joblib`.
`pytest` also depends on the saved model file, so rerun `python train_model.py` whenever you change the training code or package versions.