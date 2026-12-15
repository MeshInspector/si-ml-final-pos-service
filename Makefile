build:
	docker build -t final-position-lambda:latest .

test:
	pytest -q
