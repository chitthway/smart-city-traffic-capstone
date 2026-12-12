-- Task 1.3: Holiday temperature analysis (2015 - 2017) for New Year's Day & Labor Day
SELECT
    strftime('%Y', date_time) AS year,
    holiday,
    COUNT(*) AS hours_recorded,
    ROUND(AVG(temp), 2) AS avg_temp_k,
    ROUND(AVG(temp) - 273.15, 2) AS avg_temp_c,
    ROUND(MIN(temp) - 273.15, 2) AS min_temp_c,
    ROUND(MAX(temp) - 273.15, 2) AS max_temp_c,
    ROUND(AVG(traffic_volume), 2) AS avg_traffic_volume
FROM traffic_data
WHERE holiday IN ('New Years Day', 'Labor Day')
  AND strftime('%Y', date_time) BETWEEN '2015' AND '2017'
GROUP BY year, holiday
ORDER BY holiday, year;
