-- Task 1.1: Verify loaded dataset
SELECT
    COUNT(*) AS total_rows,
    MIN(date_time) AS min_date_time,
    MAX(date_time) AS max_date_time
FROM traffic_data;
