-- Task 1.2: Annual traffic trends (2012 - 2017)
SELECT
    strftime('%Y', date_time) AS year,
    COUNT(*) AS hourly_records,
    SUM(traffic_volume) AS total_traffic_volume,
    ROUND(AVG(traffic_volume), 2) AS avg_hourly_traffic
FROM traffic_data
WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
GROUP BY year
ORDER BY year;
