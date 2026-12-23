> A FastAPI application serving the sensor (pip install pysoftsensor[deploy]). Endpoints: GET /card – the soft sensor card;

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.deploy.make_api.html

# pysoftsensor.deploy.make_api

pysoftsensor.deploy.make_api(*sensor*, *title=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/deploy.html#make_api)

A FastAPI application serving the sensor (`pipinstallpysoftsensor[deploy]`).

Endpoints: `GET/card` – the soft sensor card; `POST/predict` – body `{"rows":[{"time":...,"<tag>":value,...},...]}` with the recent history of the inputs, returns the estimate at the last time stamp with its interval and applicability flag.
