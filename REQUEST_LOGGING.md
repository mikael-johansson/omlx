# Request logging
- We want to implement full logging to disk for every request that oMLX handles.
- This includes full Request / Response logging. HTTP headers should also be logged.
* Log Model + Model settings
* A new directory `<LOG_DIR>/requests` should be auto-created by omlx.
- Every request/response pair gets its own filename in the format `<ISO8601 timestamp>_<first 10 words of prompt>.log`
- Output should be streamed to disk, so it's possible to check output as it's generated.
- At the end of the file, all performance data should be monitored, e.g. PP/s, TG/s, TTFT, Cache usage, Cache performance, Wait time in queue, whether PP / TG were executed in parallel with other requests or not
