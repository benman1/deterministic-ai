import sys, asyncio
sys.path.insert(0, "/Users/ben/deterministic-ai-workshop")
import sys; sys.path.insert(0, "workshops/private-local-llm/airlock")
from audit import NetworkGuard
with NetworkGuard() as blocked:
    src = open("./pii_probe.py").read()
    exec(compile(src, "pii_probe", "exec"), {"__name__": "__main__"})
    src = open("./yara_probe.py").read()
    exec(compile(src, "yara_probe", "exec"), {"__name__": "__main__"})
print("OUTBOUND ATTEMPTS BLOCKED:", list(blocked))
