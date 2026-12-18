"""End-to-end agent evals: scripted scenarios where an agent has to find, explain and fix a broken run.

python -m gpuops.agenteval list
python -m gpuops.agenteval run --agent scripted --out evals/agent/scripted
python -m gpuops.agenteval run --agent chat --base-url http://127.0.0.1:11434/v1 --model qwen3:8b --out ...
python -m gpuops.agenteval report evals/agent/scripted
"""
