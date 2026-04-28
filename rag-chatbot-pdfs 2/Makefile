.PHONY: install run test eval clean

install:
	pip install -r requirements.txt

run:
	streamlit run app.py

test:
	pytest -q

eval:
	python -m src.eval

clean:
	rm -rf .chroma .pytest_cache __pycache__ src/__pycache__ tests/__pycache__
