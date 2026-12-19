"""Local in-process mock benchmark; does not measure AWS or model latency."""
import asyncio
import json
import statistics
import time
import httpx
from traceserve.app import make_app

async def main():
    count, concurrency = 100, 10
    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=make_app("mock", "", observability=False)),
                                 base_url="http://test") as client:
        async def one():
            async with semaphore:
                start = time.perf_counter()
                response = await client.post("/v1/summarize", json={"text": "Example synthetic document."*15})
                return response.status_code, (time.perf_counter()-start)*1000
        results = await asyncio.gather(*(one() for _ in range(count)))
    latency = sorted(t for _,t in results)
    success = sum(code == 200 for code,_ in results)
    print(json.dumps({"mode": "in-process ASGI mock", "requests": count, "concurrency": concurrency,
                      "http_200": success, "success_pct": 100*success/count,
                      "median_ms": round(statistics.median(latency), 2),
                      "p95_ms": round(latency[94], 2)}, indent=2))

if __name__ == "__main__":
    asyncio.run(main())
