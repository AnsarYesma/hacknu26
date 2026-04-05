Иногда на сервере будут обновляться эти значения. Нужно их вывести. 
Anomalous sensors нужно превратить в call to action, i.e. "Проверьте температуру масла"

{
  "locomotive_id": 123456,
  "timestamp": "2024-01-01 00:01:29",
  "alert": false,
  "health": 87.0,
  "status": "good",
  "sensor_importance": {
    "TP2": 0.012341,
    "TP3": 0.003201,
    "H1": 0.008912,
    "DV_pressure": 0.009871,
    "Reservoirs": 0.002341,
    "Oil_temperature": 0.001234
  },
  "anomalous_sensors": ["TP2"]
}