# Weather Provider and Fields

Provider: Open-Meteo.

Geocoding endpoint parameters: `name`, `count=1`, `language=en`, `format=json`.

Forecast endpoint parameters: latitude, longitude, `current=temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m`, `daily=temperature_2m_max,temperature_2m_min,precipitation_sum`, `timezone=auto`, `forecast_days=3`.

Returned fields: location, latitude, longitude, temperature (C), humidity (%), precipitation (mm), wind speed (km/h), WMO-derived condition, 3-day forecast summary, availability, and status note.

Source: `app/services/weather_service.py` and `app/core/schemas.py`.
