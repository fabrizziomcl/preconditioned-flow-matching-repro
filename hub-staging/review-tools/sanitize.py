"""Offline redaction helpers for a private review copy, not a publication guarantee."""
import re

RULES = (
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----", "[REDACTED KEY]"),
    (r"\b(?:hf_[A-Za-z0-9]{15,}|gh[pousr]_[A-Za-z0-9]{15,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{15,}|AKIA[A-Z0-9]{16}|xox[baprs]-[A-Za-z0-9-]{12,}|eyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,})\b", "[REDACTED TOKEN]"),
    (r"(?i)(\b(?:authorization\s*[:=]\s*(?:bearer\s+)?|(?:api[_-]?key|access[_-]?token|token|secret|password)\s*[:=]\s*['\"]?))[A-Za-z0-9_/+=.-]{8,}", r"\1[REDACTED VALUE]"),
    (r"(?i)(https?://[^\s<>'\"?]+)\?[^\s<>'\"]+", r"\1?[REDACTED QUERY]"),
    (r"(?i)\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b", "[REDACTED EMAIL]"),
    (r"(?i)(?<![A-Za-z0-9_/])(?:/home/|/Users/|/workspace/|/root/|/content/|[A-Z]:\\Users\\)[^\s<>'\";,\]\]]+", "[REDACTED PATH]"),
    (r"(?i)https?://(?:www\.)?(?:chatgpt\.com/(?:c|dots|work)/|mail\.google\.com/|discord(?:app)?\.com/invite/|discord\.gg/)[^\s<>'\"]+", "[REDACTED PRIVATE LINK]"),
    (r"\x1b\[[0-?]*[ -/]*[@-~]", ""),
)
PATTERNS = tuple((re.compile(pattern), repl) for pattern, repl in RULES)
PRIVATE_KEYS = {
    "base_instructions", "system_prompt", "systemprompt", "developer_instructions",
    "instructions", "reasoning_content", "reasoningcontent", "encrypted_content",
    "image_url", "screenshot", "access_token", "refresh_token", "api_key", "password",
    "authorization", "provider_token", "cwd", "workspace_root", "device_id", "account_user_id",
}


def clean_text(s):
    for pat, replacement in PATTERNS:
        s = pat.sub(replacement, s)
    return s


def clean(value):
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, list):
        return [clean(x) for x in value]
    if isinstance(value, dict):
        ans = {}
        for k, v in value.items():
            key = str(k)
            if key.casefold().replace("-", "_") in PRIVATE_KEYS:
                ans[clean_text(key)] = "[REDACTED PRIVATE FIELD]"
            else:
                ans[clean_text(key)] = clean(v)
        if str(value.get("role", "")).casefold() in {"system", "developer"}:
            for key in ("content", "text"):
                if key in ans:
                    ans[key] = "[REDACTED PRIVATE INSTRUCTIONS]"
        if str(value.get("type", "")).casefold() in {"reasoning", "image", "input_image", "output_image"}:
            for key in ("content", "text", "summary", "data"):
                if key in ans:
                    ans[key] = "[REDACTED PRIVATE CONTENT]"
        return ans
    return value
