# Noise runs

8 timed runs after 1 warm-up, on JOB queries 8a, 8d, 10a, 17e, 32b, to see how many warm-ups a query needs before its times settle.

    python scripts/run_queries.py job --only 8a 8d 10a 17e 32b --warmups 1 --runs 8 --out <file>

- `job_8runs.parquet`: taken while another job had the machine busy (load 87-173). Don't read its times as the real speed of these queries.
- `job_8runs_quiet.parquet`: same command on a quiet machine (load 5-18). Use this one.

In the quiet run 10a, 32b and 8d settle by the third timed run. 17e and 8a stay erratic through all 8.
