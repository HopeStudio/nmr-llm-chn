import os
import json
import time

import requests
from dotenv import load_dotenv

from prompts import system_prompt

# loading variables from .env file
load_dotenv()
DEEPSEEK_KEY = os.getenv("DEEPSEEK_KEY", "")
BIGMODEL_KEY = os.getenv("BIGMODEL_KEY", "")
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
XIAOMI_API_KEY = os.getenv("XIAOMI_API_KEY", "")
DOUBAO_API_KEY = os.getenv("DOUBAO_API_KEY", "")
ALIYUN_CODING_API_KEY = os.getenv("ALIYUN_CODING_API_KEY", "")
KIMI_API_KEY = os.getenv("KIMI_API_KEY", "") or os.getenv("MOONSHOT_API_KEY", "")
TENCENT_HUNYUAN_API_KEY = os.getenv("TENCENT_HUNYUAN_API_KEY", "") or os.getenv("HUNYUAN_API_KEY", "")
MINIMAX_API_KEY = os.getenv("MINIMAX_API_KEY", "")


class LLMRequestError(RuntimeError):
	pass


class LLMTimeoutError(LLMRequestError):
	pass


def _read_openai_chat_stream(
	response: requests.Response,
	model_series: str,
	max_elapsed_seconds: int | None = None,
) -> str:
	parts = []
	start_time = time.monotonic()
	try:
		for line in response.iter_lines(decode_unicode=True):
			if max_elapsed_seconds and time.monotonic() - start_time > max_elapsed_seconds:
				raise LLMTimeoutError(
					f"{model_series} API stream exceeded {max_elapsed_seconds} seconds before completion"
				)
			if not line:
				continue
			if line.startswith(":"):
				continue
			if line.startswith("data:"):
				line = line[len("data:") :].strip()
			if line == "[DONE]":
				break
			try:
				event = json.loads(line)
			except json.JSONDecodeError:
				continue
			choices = event.get("choices") or []
			if not choices:
				continue
			delta = choices[0].get("delta") or choices[0].get("message") or {}
			content = delta.get("content")
			if content:
				parts.append(content)
	except requests.RequestException as e:
		if not parts:
			raise LLMRequestError(f"{model_series} API stream failed before content: {e}") from e
	text = "".join(parts)
	if not text:
		raise LLMRequestError(f"{model_series} API returned empty streamed content")
	return text


def call_cloud_model(
	prompt: str,
	model_series: str,
	model_name: str,
	temperature: float = 0.0,
	top_p: float = 0.95,
	request_timeout_seconds: int | None = None,
) -> str:
	if not model_series:
		raise ValueError("model_series cannot be empty")
	if not model_name:
		raise ValueError("model_name cannot be empty")

	if model_series.lower() == "deepseek":
		url = "https://api.deepseek.com/chat/completions"
		key = DEEPSEEK_KEY
	elif model_series.lower() == "bigmodel":
		url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
		key = BIGMODEL_KEY
	elif model_series.lower() == "qwen":
		url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
		key = QWEN_API_KEY
	elif model_series.lower() == "aliyun-coding":
		url = "https://coding.dashscope.aliyuncs.com/v1/chat/completions"
		key = ALIYUN_CODING_API_KEY
	elif model_series.lower() == "xiaomi":
		url = "https://api.xiaomimimo.com/v1/chat/completions"
		key = XIAOMI_API_KEY
	elif model_series.lower() == "doubao":
		url = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
		key = DOUBAO_API_KEY
	elif model_series.lower() in {"kimi", "moonshot"}:
		url = "https://api.moonshot.cn/v1/chat/completions"
		key = KIMI_API_KEY
	elif model_series.lower() in {"tencent", "hunyuan"}:
		url = "https://tokenhub.tencentmaas.com/v1/chat/completions"
		key = TENCENT_HUNYUAN_API_KEY
	elif model_series.lower() == "minimax":
		url = "https://api.minimaxi.com/v1/chat/completions"
		key = MINIMAX_API_KEY
	else:
		raise ValueError(f"Unsupported model_series: {model_series}")

	if not key:
		raise LLMRequestError(f"Missing API key for model_series={model_series}")

	headers = {
		"Authorization": f"Bearer {key}",
		"Content-Type": "application/json",
	}

	messages = [
		{"role": "system", "content": system_prompt},
		{"role": "user", "content": prompt},
	]
	payload = {
		"model": model_name,
		"messages": messages,
	}

	if model_series.lower() in {"kimi", "moonshot"}:
		# Kimi K2.5 rejects custom temperature/top_p values; use provider defaults.
		payload["thinking"] = {"type": "disabled"}
	else:
		payload["temperature"] = temperature
		payload["top_p"] = top_p

	if model_series.lower() in {"deepseek", "minimax"}:
		payload["stream"] = True

	if model_series.lower() == "minimax":
		payload["max_completion_tokens"] = 65536

	try:
		# Cloud reasoning models can take longer on harder samples, so use a
		# longer read timeout to reduce benchmark aborts from transient slowness.
		read_timeout = 600
		if request_timeout_seconds:
			read_timeout = max(1, min(read_timeout, request_timeout_seconds))
		response = requests.post(
			url,
			headers=headers,
			json=payload,
			timeout=(30, read_timeout),
			stream=(model_series.lower() in {"deepseek", "minimax"}),
		)
	except requests.Timeout as e:
		raise LLMTimeoutError(
			f"{model_series} API call exceeded {request_timeout_seconds or 600} seconds without a response"
		) from e
	except requests.RequestException as e:
		raise LLMRequestError(f"Failed to reach {model_series} API at {url}: {e}") from e

	if response.status_code == 200:
		if model_series.lower() in {"deepseek", "minimax"}:
			return _read_openai_chat_stream(response, model_series, request_timeout_seconds)
		return response.json()["choices"][0]["message"]["content"]

	raise LLMRequestError(f"{model_series} API returned status {response.status_code}: {response.text}")
